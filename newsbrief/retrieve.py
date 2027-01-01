"""步驟 2：檢索。輸入一句線索，找出「在那之前」發布的相關報導。

三種訊號：BM25（字面）、向量（語意）、時間（新聞越近越相關）。
"""
from functools import cached_property

import duckdb
import hashlib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from .config import DB, EMBED_MODEL, VECTORS, SEARCH

QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："  # bge 官方建議的查詢前綴


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def vector_key(docs, model_dir):
    digest = hashlib.sha256(b"bge-cls-t2s-512-v1")
    for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "vocab.txt"):
        digest.update(file_hash(model_dir / name).encode())
    for doc in docs:
        digest.update(doc.encode() + b"\0")
    return digest.hexdigest()


def load_articles(path=DB):
    with duckdb.connect(str(path), read_only=True) as con:
        return con.execute("SELECT id, title, date, body, desks FROM articles ORDER BY id").df()


def tokenize(text):
    """中文切成相鄰兩字，英文數字保留整個詞。

    不用斷詞工具：突發新聞常有字典沒有的新人名、新地名，切錯就找不到。
    """
    import re
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        tokens += [run[i:i + 2] for i in range(len(run) - 1)] or [run]
    return tokens


def past_bm25(query_counts, lengths):
    """只用當時可見的文章算詞頻、文件頻率和平均長度。"""
    n = len(lengths)
    df = (query_counts > 0).sum(axis=0)
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
    norm = 1.2 * (0.25 + 0.75 * lengths / lengths.mean())
    return (idf * query_counts * 2.2 / (query_counts + norm[:, None])).sum(axis=1)


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.cv = CountVectorizer(analyzer=tokenize, dtype=np.float32)
        tf = self.cv.fit_transform(docs).tocsr()
        length = np.asarray(tf.sum(1)).ravel()
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        rows = np.repeat(np.arange(len(docs)), np.diff(tf.indptr))
        norm = k1 * (1 - b + b * length / length.mean())
        weight = idf[tf.indices] * tf.data * (k1 + 1) / (tf.data + norm[rows])
        self.matrix = sparse.csr_matrix((weight, tf.indices, tf.indptr), tf.shape)

    def scores(self, query):
        q = self.cv.transform([query])
        q.data[:] = 1
        return (self.matrix @ q.T).toarray().ravel()


class Embedder:
    """bge-small-zh。模型主要以簡體訓練，所以可以選擇先把輸入轉成簡體。"""

    def __init__(self, to_simplified=True, model_dir=EMBED_MODEL):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModel.from_pretrained(model_dir).to(self.device).eval()
        self.convert = str
        if to_simplified:
            from opencc import OpenCC
            table = {}
            cc = OpenCC("t2s")

            def convert(text):  # 逐字轉換並快取，比整段轉換快很多
                for c in set(text) - table.keys():
                    table[c] = cc.convert(c)
                return "".join(map(table.__getitem__, text))
            self.convert = convert

    def encode(self, texts, batch=64):
        texts = [self.convert(t) for t in texts]
        order = np.argsort([-len(t) for t in texts])  # 長度相近的放一起，減少補齊浪費
        out = np.zeros((len(texts), self.model.config.hidden_size), np.float32)
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = self.tok([texts[i] for i in idx], padding=True, truncation=True,
                           max_length=512, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                v = self.model(**enc).last_hidden_state[:, 0]  # [CLS] 向量
                out[idx] = self.torch.nn.functional.normalize(v, dim=1).cpu().numpy()
        return out

    def encode_query(self, texts):
        return self.encode([QUERY_PREFIX + t for t in texts])


class Retriever:
    # 這五個值由 evaluation/eval_retrieve.py 在 2021 年以前的資料上選出
    DENSE_WEIGHT = SEARCH["DENSE_WEIGHT"]
    RECENCY_WEIGHT = SEARCH["RECENCY_WEIGHT"]
    RECENCY_DAYS = SEARCH["RECENCY_DAYS"]
    MIN_SIMILARITY = SEARCH["MIN_SIMILARITY"]
    MAX_GAP = SEARCH["MAX_GAP"]

    def __init__(self, articles=None, vectors=None):
        self.articles = load_articles() if articles is None else articles
        self.dates = self.articles["date"].to_numpy("datetime64[D]")
        docs = (self.articles["title"] + "\n" + self.articles["body"]).tolist()
        self.bm25 = BM25(docs)
        self._docs = docs
        self._vectors = vectors

    @cached_property
    def embedder(self):
        return Embedder()

    @cached_property
    def vectors(self):
        if self._vectors is not None:
            return self._vectors
        key = vector_key(self._docs, EMBED_MODEL)
        path = VECTORS.with_name(f"vectors-{key}.npy")
        if path.exists():
            v = np.load(path, allow_pickle=False)
            if v.shape == (len(self._docs), 512) and np.isfinite(v).all():
                return v
        v = self.embedder.encode(self._docs)
        np.save(path, v)
        return v

    @cached_property
    def word_counts(self):
        """推薦回溯指定日期時才需要原始詞頻，按查詢詞取欄。"""
        counts = self.bm25.cv.transform(self._docs).tocsc()
        return counts, np.asarray(counts.sum(axis=1)).ravel()

    def signals(self, query, before, query_vector=None, exclude=None):
        """回傳可檢索文章的位置與兩種分數。只看 before 當天或更早的文章，避免偷看未來。"""
        ok = self.dates <= np.datetime64(before)
        if exclude is not None:
            ok[exclude] = False
        idx = np.flatnonzero(ok)
        if query_vector is None:
            query_vector = self.embedder.encode_query([query])[0]
        return idx, self.bm25.scores(query)[idx], self.vectors[idx] @ query_vector

    def fuse(self, idx, lexical_rank, dense_rank, before, wd=None, wr=None, days=None):
        """RRF 融合：只用名次，不用處理兩種分數尺度不同的問題。再加上時間加權。"""
        wd = self.DENSE_WEIGHT if wd is None else wd
        wr = self.RECENCY_WEIGHT if wr is None else wr
        days = self.RECENCY_DAYS if days is None else days
        score = (1 - wd) / (60 + lexical_rank) + wd / (60 + dense_rank)
        age = (np.datetime64(before) - self.dates[idx]).astype(int)
        return score * (1 + wr * np.exp(-age / days))

    def search(self, query, before, k=5, exclude=None):
        idx, lexical, dense = self.signals(query, before, exclude=exclude)
        score = self.fuse(idx, rank(lexical), rank(dense), before)
        top = top_k(score, k)
        if len(top):
            top = top[dense[top] >= max(self.MIN_SIMILARITY, dense[top].max() - self.MAX_GAP)]
        hits = self.articles.iloc[idx[top]].copy()
        hits["score"], hits["similarity"] = score[top], dense[top]
        return hits


def top_k(scores, k):
    """只排序前 k 名，比全部排序快。"""
    k = min(k, len(scores))
    part = np.argpartition(-scores, k - 1)[:k] if k else np.array([], int)
    return part[np.argsort(-scores[part], kind="stable")]


def rank(scores):
    r = np.empty(len(scores), np.int64)
    r[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
    return r
