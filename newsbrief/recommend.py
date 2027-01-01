"""延伸閱讀。只使用查詢日之前的新聞，不依賴讀者身分或點擊量。"""
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import numpy as np

from .retrieve import past_bm25, rank

POOL = 50
DUPLICATE = 0.95
WEIGHT = 1.0  # 開發集選擇只依相關性排序，MMR 留給離線比較
DAYS = 30
TAIPEI = timezone(timedelta(hours=8))


def normalized(title):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", title).casefold())


@lru_cache(maxsize=1)
def title_ids(r):
    ids = {}
    for i, title in enumerate(r.articles.title):
        ids.setdefault(normalized(title), []).append(i)
    return ids


def signals(r, title, day, exclude_ids=(), vector=None):
    # 先按日期限制詞頻統計。已讀狀態只影響候選，不應改變語料的 IDF。
    idx = np.flatnonzero(r.dates < np.datetime64(day))
    if not len(idx):
        return idx, np.array([]), np.array([])
    counts, lengths = r.word_counts
    columns = r.bm25.cv.transform([title]).indices
    lexical = past_bm25(counts[:, columns][idx].toarray(), lengths[idx])
    excluded = [*exclude_ids, *title_ids(r).get(normalized(title), ())]
    keep = ~np.isin(idx, excluded)
    idx = idx[keep]
    if vector is None:
        vector = r.embedder.encode_query([title])[0]
    return idx, lexical[keep], r.vectors[idx] @ vector


def candidates(r, day, idx, lexical, dense, *, method="time", days=DAYS, thresholded=True):
    if not len(idx):
        return idx, np.array([])
    if method in ("bm25", "dense"):
        score = lexical if method == "bm25" else dense
    else:
        score = r.fuse(idx, rank(lexical), rank(dense), day,
                       wr=0 if method == "hybrid" else None, days=days)
    # idx 按文章 ID 遞增，穩定排序保留同分順序。
    top = np.argsort(-score, kind="stable")[:POOL]
    if not thresholded:
        return idx[top], score[top]
    if method == "bm25":
        top = top[lexical[top] > 0]
        return idx[top], score[top]
    threshold = max(r.MIN_SIMILARITY, dense[top].max() - r.MAX_GAP)
    top = top[dense[top] >= threshold]
    return idx[top], score[top]


def rerank(r, pool, scores, limit, weight=0.9, duplicate=DUPLICATE):
    if not len(pool):
        return []
    order = np.lexsort((pool, -scores))
    pool, scores = pool[order], scores[order]
    vectors = r.vectors[pool]
    similarity = vectors @ vectors.T
    unique, seen = [], set()
    for pos, article in enumerate(pool):
        key = normalized(r.articles.at[article, "title"])
        if key in seen or (unique and similarity[pos, unique].max() >= duplicate):
            continue
        seen.add(key)
        unique.append(pos)
    if weight == 1:
        return pool[unique[:limit]].tolist()
    relevance = (scores - scores.min()) / max(float(np.ptp(scores)), 1e-12)
    selected = []
    while unique and len(selected) < limit:
        penalty = similarity[:, selected].max(axis=1) if selected else 0
        score = weight * relevance - (1 - weight) * penalty
        best = max(unique, key=lambda i: (score[i], -pool[i]))
        selected.append(best)
        unique.remove(best)
    return pool[selected].tolist()


def recommend(r, *, article_id=None, title=None, limit=5, exclude_ids=()):
    day = datetime.now(TAIPEI).date()
    if article_id is not None:
        if not 0 <= article_id < len(r.articles):
            raise ValueError("找不到指定文章")
        title = r.articles.at[article_id, "title"]
        day = r.dates[article_id].astype("datetime64[D]").item()
    if not normalized(title):
        return []
    idx, lexical, dense = signals(r, title, day, exclude_ids)
    pool, scores = candidates(r, day, idx, lexical, dense)
    items = []
    for i in rerank(r, pool, scores, limit, WEIGHT):
        row = r.articles.iloc[i]
        reason = "關鍵字與語意相關" if lexical[np.searchsorted(idx, i)] > 0 else "語意相關"
        items.append(dict(id=i, title=row.title, date=str(row.date)[:10], reason=reason))
    return items
