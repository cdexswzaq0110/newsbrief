"""本機閱讀實驗。session 是按時間排列的文章 ID，向量最後一維是文章內容特徵。"""
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from .config import SEED


def profile(vectors, history):
    recent = history[-5:]
    weights = np.arange(1, len(recent) + 1)
    return np.average(vectors[recent], axis=0, weights=weights).astype("float32")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def interactions(sessions, size):
    pairs = [(row, i) for row, history in enumerate(sessions) for i in set(history)]
    if not pairs:
        return csr_matrix((len(sessions), size), dtype=np.float32)
    rows, cols = zip(*pairs)
    return csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(sessions), size))


def collaborative(matrix, history):
    """只算讀過的文章對全庫的相似度，避免建立 N × N 矩陣。"""
    seen = list(set(history))
    shared = matrix[:, seen]
    popularity = np.sqrt(np.maximum(matrix.sum(axis=0).A1, 1))
    item = (shared.T @ matrix).toarray() / popularity[seen, None] / popularity
    similarity = shared.sum(axis=1).A1 / np.sqrt(np.maximum(matrix.sum(axis=1).A1, 1) * len(seen))
    neighbors = np.argsort(-similarity, kind="stable")[:20]
    user = similarity[neighbors] @ matrix[neighbors]
    return item.mean(axis=0), np.asarray(user).ravel()


def factorize(matrix):
    components = min(32, min(matrix.shape) - 1)
    if components < 1 or not matrix.nnz:
        return None
    return TruncatedSVD(components, random_state=SEED).fit(matrix).components_.T


def train(vectors, sessions, epochs=8):
    """兩個獨立的線性投影。每批每個目標只保留一例，避免同篇互為負例。"""
    import torch
    from torch.nn import functional as F

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    pairs = [(profile(vectors, h[:j]), h[j]) for h in sessions for j in range(1, len(h))]
    if len({target for _, target in pairs}) < 2:
        raise ValueError("至少需要兩種不同的下一篇點擊目標")
    x = torch.tensor(np.stack([q for q, _ in pairs]), dtype=torch.float32)
    y = np.array([i for _, i in pairs])
    user = torch.nn.Linear(x.shape[1], 64, bias=False)
    item = torch.nn.Linear(x.shape[1], 64, bias=False)
    optimizer = torch.optim.Adam([*user.parameters(), *item.parameters()], lr=.003)
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for offset in range(0, len(y), 64):
            batch = order[offset:offset+64]
            _, first = np.unique(y[batch], return_index=True)
            batch = batch[first]
            if len(batch) < 2:
                continue
            u = F.normalize(user(x[batch]))
            v = F.normalize(item(torch.as_tensor(vectors[y[batch]], dtype=torch.float32)))
            loss = F.cross_entropy(u @ v.T / .07, torch.arange(len(batch)))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return user.weight.detach().numpy().T, item.weight.detach().numpy().T


def hybrid_scores(vectors, query, history, matrix, factors, tower):
    """共用離線與網頁權重。向量索引只負責雙塔的前 100 名。"""
    scores = {"content": vectors @ unit(query)}
    combined = scores["content"].copy()
    if matrix.nnz:
        item, user = collaborative(matrix, history[-5:])
        scores.update(item_cf=item, user_cf=user)
        combined += .25 * unit(item) + .2 * unit(user)
        if factors is not None:
            scores["svd"] = factors @ factors[history[-5:]].mean(axis=0)
            combined += .15 * unit(scores["svd"])
    if tower:
        ids = tower.search(query, 100)
        combined[ids] += .25 / (1 + np.arange(len(ids)) / 10)
    scores["hybrid"] = combined
    return scores


class TowerIndex:
    """FAISS 內積索引。缺少套件時用同一份正規化向量精確搜尋。"""
    def __init__(self, vectors, user, item):
        self.user, self.item = user, item
        self.index = None
        try:
            import faiss
            self.index = faiss.IndexFlatIP(item.shape[1])
        except ImportError:
            pass
        self.embeddings = np.empty((0, item.shape[1]), dtype=np.float32)
        self.add(vectors)

    def add(self, vectors):
        rows = np.ascontiguousarray(unit(vectors @ self.item), dtype=np.float32)
        if self.index is not None:
            self.index.add(rows)
        self.embeddings = np.vstack((self.embeddings, rows))

    def search(self, query, limit):
        q = np.ascontiguousarray(unit(query @ self.user).reshape(1, -1), dtype=np.float32)
        limit = min(limit, len(self.embeddings))
        if self.index is not None:
            return self.index.search(q, limit)[1][0]
        return np.argsort(-(self.embeddings @ q[0]), kind="stable")[:limit]
