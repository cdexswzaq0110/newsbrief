"""查證第三步：替每一句主張，從官方公告裡找出最相關的原文段落。

難處在於主張是中文、公告常是英文。解法是兩條路一起找：
- 字面：產品名、型號、數字在兩種語言長得一樣（GPT-5.6、14、API），直接比對就很準。
- 語意：多語向量模型把「等待期」和 waiting period 放到相近的位置，補足字面找不到的部分。
"""
import hashlib
import re
from dataclasses import dataclass

import numpy as np

from .config import MULTILINGUAL_MODEL
from .facts import digits, missing_names
from .retrieve import BM25, file_hash, rank, top_k

SENTENCE = re.compile(r"(?<=[。！？])|(?<=[.!?][”\"’)])\s+|(?<=[.!?])\s+(?=[A-Z“\"0-9])")
WINDOW = 420              # 一段最多幾個字元。太長會稀釋重點，太短會缺少前後文


@dataclass
class Passage:
    document: dict        # 哪一份公告的哪一版
    heading: str          # 所在的小標題，幫助判斷這段在講什麼
    text: str             # 原文，一字不改

    @property
    def context(self):
        """給模型看的版本：標題加原文。單看「This change doesn’t affect the API」不知道在講哪個改變。"""
        title = re.sub(r"\s*20\d\d-\d\d-\d\d$", "", self.document["title"])
        head = " / ".join(dict.fromkeys(x for x in (title, self.heading) if x))
        return f"{self.document['publisher']}｜{head}\n{self.text}"


def sentences(text):
    return [s.strip() for s in SENTENCE.split(text) if s and s.strip()]


def quotable(text):
    """分類標籤、作者名字、播放器提示都不是能引用的句子。"""
    chinese = len(re.findall(r"[\u4e00-\u9fff]", text))
    return (chinese >= 12 or len(text) >= 40) and "browser does not support" not in text


def split(document):
    """一份公告切成很多段。整段放得下就不切；太長才以句子為單位切開，前後段重疊一句。"""
    out, heading = [], ""
    for line in document["body"].split("\n"):
        if line.startswith("# "):
            heading = line[2:]
            continue
        if not quotable(line):
            continue
        group = []
        for s in [line] if len(line) <= WINDOW else sentences(line):
            if group and sum(map(len, group)) + len(s) > WINDOW:
                out.append(Passage(document, heading, " ".join(group)))
                group = group[-1:] if len(group[-1]) < WINDOW / 2 else []
            group.append(s)
        out.append(Passage(document, heading, " ".join(group)))
    return out


class MultilingualEmbedder:
    """multilingual-e5-small：同一個意思的中文和英文，向量會很接近。"""

    def __init__(self, folder=MULTILINGUAL_MODEL, ledger=None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModel.from_pretrained(folder).to(self.device).eval()
        self.remember(ledger, file_hash(folder / "model.safetensors")[:10])      # 換模型就換一組

    def remember(self, ledger, version):
        """把算過的向量存在紀錄本。服務重開、多開一台或公告更新時，只算沒算過的段落。"""
        self.ledger, self.version = ledger, version
        self.known = {k: np.frombuffer(v, np.float32) for k, v in ledger.vectors(version).items()} if ledger else {}

    def encode(self, texts, prefix="passage: "):
        """這個模型規定：查詢前面加 query:，被找的文件前面加 passage:。"""
        if prefix != "passage: ":
            return self._encode(texts, prefix)
        if not texts:
            return self._encode(texts, prefix)
        keys = [hashlib.sha256(t.encode()).hexdigest()[:20] for t in texts]
        new = {k: t for k, t in zip(keys, texts) if k not in self.known}
        if new:
            found = dict(zip(new, self._encode(list(new.values()), prefix)))
            if self.ledger:
                self.ledger.keep_vectors(self.version, {k: v.tobytes() for k, v in found.items()})
            self.known |= found
        return np.stack([self.known[k] for k in keys])

    def _encode(self, texts, prefix, batch=32):
        """同一批的段落要補空白到一樣長，而空白也會被計算。長度相近的放一起，計算量少四成。"""
        ids = self.tok([prefix + t for t in texts], truncation=True, max_length=512)["input_ids"] if texts else []
        order, blank = sorted(range(len(ids)), key=lambda i: len(ids[i])), self.tok.pad_token_id
        out = np.zeros((len(ids), self.model.config.hidden_size), np.float32)
        for s in range(0, len(order), batch):
            part = order[s:s + batch]
            width = len(ids[part[-1]])                           # 排過序，最後一個就是這批最長的
            tokens = self.torch.tensor([ids[i] + [blank] * (width - len(ids[i])) for i in part], device=self.device)
            mask = (tokens != blank).long()
            with self.torch.inference_mode():
                hidden = self.model(input_ids=tokens, attention_mask=mask).last_hidden_state
            mean = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)        # 平均所有字的向量，空白不算
            out[part] = self.torch.nn.functional.normalize(mean, dim=1).cpu().numpy()
        if not np.isfinite(out).all():                           # 某些電腦的 PyTorch 開多個執行緒時，會算錯卻不報錯
            raise ValueError("向量裡有無效的數字，這個環境算不對，不能拿來搜尋")
        return out


class EvidenceIndex:
    """把看得到的公告切段、建索引。先挑出最可能的幾份公告，再從裡面找段落。

    參數在 evaluation/ai_claims.json 的開發組選出，保留組沒有參與。
    """
    ARTICLES = 5          # 先留下幾份公告
    DENSE_WEIGHT = 0.6    # 語意占六成、字面占四成
    PRIOR = 0.6           # 公告排名越前面，裡面的段落加越多分

    def __init__(self, documents, embedder):
        self.passages = [p for d in documents for p in split(d)]
        self.embedder = embedder
        self.owner = np.array([p.document["id"] for p in self.passages])
        self.days = np.array([p.document["published"] for p in self.passages], "datetime64[D]")
        self.kinds = np.array([p.document["kind"] for p in self.passages])
        self.full = {d["id"]: f"{d['publisher']} {d['title']} {d['body']}" for d in documents}
        lines = [(i, s) for i, p in enumerate(self.passages) for s in sentences(p.text) if len(s) >= 12]
        self.line_owner = np.array([i for i, _ in lines], int)
        if self.passages:
            texts, contexts = [p.text for p in self.passages], [p.context for p in self.passages]
            self.bm25_text, self.bm25_context = BM25(list(map(digits, texts))), BM25(list(map(digits, contexts)))
            self.v_text, self.v_context = embedder.encode(texts), embedder.encode(contexts)
            self.v_line = embedder.encode([s for _, s in lines])

    def _mix(self, lexical, dense):
        w = self.DENSE_WEIGHT
        return (1 - w) / (60 + rank(lexical)) + w / (60 + rank(dense))

    def search(self, claim, before, k=20, topic="", kind="official", about=()):
        """回傳 [(段落, 分數)]。topic 是稿件標題，用來找對公告；before 之後才發布的一律看不到。

        about 是前文的主角。句子自己沒寫主角時才會有值，這時只看提到它的公告。
        """
        if not self.passages:
            return []
        seen = (self.days <= np.datetime64(before)) & (self.kinds == kind)
        if about:
            seen &= self._mention(lambda text: any(name in text for name in about))
        vectors = self.embedder.encode([claim, f"{topic}。{claim}"], "query: ")
        hits = self._find(claim, topic, vectors, np.flatnonzero(seen), k)
        if all(missing_names(claim, p.context) for p, _ in hits):      # 一段都沒提到主角，代表找錯公告了
            named = self._mention(lambda text: not missing_names(claim, text))
            hits = self._find(claim, topic, vectors, np.flatnonzero(seen & named), k) or hits
        return hits

    def _mention(self, test):
        """哪些段落屬於「全文通過 test」的公告。"""
        return np.isin(self.owner, [i for i, text in self.full.items() if test(text)])

    def _find(self, claim, topic, vectors, idx, k):
        """只在 idx 這些段落裡找。"""
        if not len(idx):
            return []
        q, q_topic = vectors
        # 第一段：哪幾份公告最相關？看每份公告最好的兩段
        wide = self._mix(self.bm25_context.scores(digits(f"{topic} {claim}"))[idx], self.v_context[idx] @ q_topic)
        owners = self.owner[idx]
        best = {o: np.sort(wide[owners == o])[-2:].mean() for o in dict.fromkeys(owners)}
        place = {o: i for i, o in enumerate(sorted(best, key=best.get, reverse=True)[:self.ARTICLES], 1)}
        idx = idx[[o in place for o in owners]]
        # 第二段：在這幾份裡找段落。一段裡只要有一句很像就算，所以同時看整段和最像的那一句
        line = np.full(len(self.passages), -1.0)
        np.maximum.at(line, self.line_owner, self.v_line @ q)
        near = self._mix(self.bm25_text.scores(digits(claim))[idx], (self.v_text @ q + line)[idx])
        near *= 1 + self.PRIOR / (1 + np.array([place[o] for o in self.owner[idx]]))
        return [(self.passages[idx[i]], float(near[i])) for i in top_k(near, k)]
