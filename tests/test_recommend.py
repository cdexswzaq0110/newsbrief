"""相關舊聞推薦：不用連外或模型，用假向量重現時間、去重、MMR 與 API 驗證。"""
from datetime import datetime
from itertools import combinations
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from newsbrief import api
from newsbrief.recommend import DAYS, DUPLICATE, TAIPEI, WEIGHT, normalized, recommend, rerank, signals
from newsbrief.retrieve import Retriever

# 查詢向量是 e0。每篇的用途：
# 0 查詢文章；1 基準；2 與 1 正規化標題相同但向量不近（只會被標題規則去掉）；
# 3 標題不同但向量與 1 近重複（只會被向量規則去掉）；4 與 1 相關但獨立；
# 5 和 0 同一天、與其他文章正交（MMR 的「不同方向」）；6 在 0 之後。
TITLES = ["颱風警報", "颱風動態", "颱風動態 ", "颱風停班", "颱風災情", "颱風後續", "未來颱風"]
DATES = ["2020-01-10", "2020-01-05", "2020-01-04", "2020-01-03", "2020-01-02", "2020-01-10", "2020-02-01"]
VECS = [[1, 0, 0, 0, 0], [1, 0, 0, 0, 0], [.92, .392, 0, 0, 0], [.99, 0, .141, 0, 0],
        [.92, 0, 0, .392, 0], [0, 0, 0, 0, 1], [.6, .8, 0, 0, 0]]


class FakeEmbedder:
    def encode_query(self, texts):
        return np.tile([1.0, 0, 0, 0, 0], (len(texts), 1))


def retriever():
    frame = pd.DataFrame(dict(id=range(7), title=TITLES, body=["颱風"] * 7, date=pd.to_datetime(DATES)))
    vectors = np.asarray(VECS, dtype=float)
    r = Retriever(frame, vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
    r.embedder = FakeEmbedder()
    return r


def check_items(r, items):
    """共同性質：欄位齊全、正規化標題不重複、彼此不是近重複。"""
    ids = [item["id"] for item in items]
    assert all(set(item) >= {"id", "title", "date", "reason"} for item in items)
    assert len({normalized(TITLES[i]) for i in ids}) == len(ids)
    assert all(r.vectors[a] @ r.vectors[b] < DUPLICATE for a, b in combinations(ids, 2))
    return ids


def test_fixture_separates_title_and_vector_duplicates():
    r = retriever()
    assert normalized(TITLES[1]) == normalized(TITLES[2]) and r.vectors[1] @ r.vectors[2] < DUPLICATE
    assert normalized(TITLES[1]) != normalized(TITLES[3]) and r.vectors[1] @ r.vectors[3] >= DUPLICATE
    assert all(r.vectors[4] @ r.vectors[i] < DUPLICATE for i in (1, 2, 3))


def test_article_id_uses_news_day():
    r = retriever()
    items = recommend(r, article_id=0)
    ids = check_items(r, items)
    assert items and set(ids) <= {1, 2, 3, 4}          # 不含自己、同日（5）與未來（6）
    assert all(item["date"] < DATES[0] for item in items)
    assert recommend(r, article_id=0) == items          # 重跑順序相同
    assert len(recommend(r, article_id=0, limit=1)) == 1


def test_title_uses_today():
    r = retriever()
    today = str(datetime.now(TAIPEI).date())
    items = recommend(r, title="颱風警報")
    ids = check_items(r, items)
    assert items and 0 not in ids                      # 正規化標題同名的文章不推薦
    assert all(item["date"] < today for item in items)
    assert recommend(r, title="颱風警報") == items
    assert recommend(r, title="  颱風警報 ") == items   # 前後空白不影響


def test_dedup_by_title_and_vector():
    r = retriever()
    # 2 只因標題、3 只因向量被去掉，4 獨立留下
    assert rerank(r, np.array([1, 2, 3, 4]), np.array([4., 3., 2., 1.]), 10) == [1, 4]
    # 沒有 1 時，2、3 都不是彼此的重複
    assert sorted(rerank(r, np.array([2, 3, 4]), np.array([3., 2., 1.]), 10)) == [2, 3, 4]


def test_mmr_prefers_different_direction():
    r = retriever()
    # 只看分數第二名是 4；4 與 1 太像，MMR 改選方向不同的 5
    assert rerank(r, np.array([1, 4, 5, 6]), np.array([1., .95, .9, 0.]), 4) == [1, 5, 4, 6]


def test_ties_break_by_id():
    r = retriever()
    assert rerank(r, np.array([5, 4]), np.array([1., 1.]), 2) == [4, 5]
    assert rerank(r, np.array([4, 5]), np.array([1., 1.]), 2) == [4, 5]


def test_empty_when_nothing_left():
    r = retriever()
    assert recommend(r, article_id=4) == []            # 最早的一篇沒有更早的文章
    assert recommend(r, article_id=0, exclude_ids=(1, 2, 3, 4)) == []


@pytest.fixture
def client(tmp_path, monkeypatch):
    fake = SimpleNamespace(retriever=retriever(), run=lambda lead, today: {})
    monkeypatch.setattr(api, "NewsBrief", lambda **kwargs: fake)
    monkeypatch.setattr(api, "open_fact_desk", lambda: None)
    monkeypatch.setattr(api, "Ledger", lambda: SimpleNamespace(name="test"))
    monkeypatch.setattr(api, "LOG", tmp_path / "desk.duckdb")
    monkeypatch.setattr(api, "RUNTIME", tmp_path)
    with TestClient(api.app) as c:
        yield c


def test_api_success(client):
    res = client.post("/recommend", json={"article_id": 0, "limit": 3, "exclude_ids": [1]})
    assert res.status_code == 200
    body = res.json()
    assert set(body) == {"items", "version"}
    ids = [item["id"] for item in body["items"]]
    assert ids and set(ids) <= {2, 3, 4} and len(ids) <= 3
    assert client.post("/recommend", json={"title": " 颱風警報 "}).json() == \
        client.post("/recommend", json={"title": "颱風警報"}).json()


@pytest.mark.parametrize("body", [
    {}, {"article_id": 0, "title": "颱風警報"}, {"title": "  "}, {"title": "甲" * 301},
    {"article_id": 0, "limit": 0}, {"article_id": 0, "limit": 11},
    {"article_id": 0, "exclude_ids": [-1]}, {"article_id": 0, "exclude_ids": list(range(101))},
])
def test_api_rejects_bad_input(client, body):
    assert client.post("/recommend", json=body).status_code == 422


def test_api_unknown_article(client):
    assert client.post("/recommend", json={"article_id": 99}).status_code == 404


def test_serving_defaults_match_published_evaluation():
    report = Path(__file__).resolve().parents[1] / "results" / "recommend.json"
    selected = json.loads(report.read_text(encoding="utf8"))["selected"]
    assert (DAYS, DUPLICATE, WEIGHT) == (selected["days"], selected["duplicate"], selected["weight"])


def test_future_words_do_not_change_past_bm25():
    r = retriever()
    idx, terms, _ = signals(r, "颱風天", "2020-01-10")
    from newsbrief.retrieve import BM25
    past = BM25([r._docs[i] for i in idx])
    np.testing.assert_allclose(terms, past.scores("颱風天"), rtol=1e-5)
    keep, partial, _ = signals(r, "颱風天", "2020-01-10", exclude_ids=[4])
    np.testing.assert_allclose(partial, terms[np.isin(idx, keep)])
