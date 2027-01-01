"""閱讀實驗：假向量、tmp_path SQLite、無網路，也不載入 faiss 或真實模型。"""
from contextlib import closing
from hashlib import sha256
import sqlite3
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from newsbrief.discovery import ReadingRoom, bandit, connect, group, router
from newsbrief.personal import TowerIndex, collaborative, factorize, interactions, profile, unit

N = 20
VECS = unit(np.random.default_rng(0).normal(size=(N, 4))).astype(np.float32)


def session(arm, start=0):
    return next(s for s in (f"{i:032x}" for i in range(start, start + 1000)) if group(s) == arm)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setitem(sys.modules, "faiss", None)  # import faiss 會丟 ImportError
    monkeypatch.delenv("NEWS_DEMO_TOWER", raising=False)


def make(folder, tower=False):
    if tower:
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "tower.npz", digest=np.array(sha256(VECS.tobytes()).hexdigest()),
                 user=np.eye(4, dtype=np.float32), item=np.eye(4, dtype=np.float32), source=np.array("測試塔"))
    articles = pd.DataFrame(dict(title=[f"新聞{i}" for i in range(N)], body=[f"內文{i}" for i in range(N)],
                                 date=pd.date_range("2024-01-01", periods=N)))
    return ReadingRoom(SimpleNamespace(vectors=VECS, articles=articles), folder)


def client(room):
    app = FastAPI()
    app.include_router(router)
    app.state.reading_room = lambda: room
    return TestClient(app)


def feed(c, s):
    return c.post("/discover/feed", json={"session": s}).json()


def event(c, s, ticket, kind):
    return c.post("/discover/event", json={"session": s, "ticket": ticket, "kind": kind})


def test_profile_weights_recent_reads_more():
    assert np.allclose(profile(VECS, [0, 1]), (VECS[0] + 2 * VECS[1]) / 3)
    assert np.allclose(profile(VECS, list(range(8))), profile(VECS, list(range(3, 8))))


def test_collaborative_user_item_and_svd():
    matrix = interactions([[0, 1], [0, 2], [3]], 5)
    item, user = collaborative(matrix, [0])
    assert item[1] > 0 and item[2] > 0 and item[3] == 0 and item[4] == 0
    assert user[1] > 0 and user[3] == 0
    factors = factorize(matrix)
    assert factors.shape == (5, 2)
    assert factorize(interactions([], 5)) is None


def test_tower_search_and_incremental_add_without_faiss():
    tower = TowerIndex(VECS, np.eye(4), np.eye(4))
    assert tower.index is None
    assert tower.search(VECS[3], 1)[0] == 3
    new = unit(np.array([[1, -1, 1, -1]], np.float32))
    tower.add(new)
    assert len(tower.embeddings) == N + 1 and tower.search(new[0], 1)[0] == N
    assert len(tower.search(VECS[0], 999)) == N + 1


def test_group_is_stable_and_cold_start_is_latest(tmp_path):
    a = session("A")
    assert group(a) == group(a) == "A"
    out = feed(client(make(tmp_path)), a)
    assert out["arm"] == "A" and out["mode"] == "內容"
    assert [i["id"] for i in out["items"]] == list(range(N - 1, N - 11, -1))
    assert {i["reason"] for i in out["items"]} == {"近期報導"}
    assert len({i["ticket"] for i in out["items"]}) == 10


def test_b_arm_explores_one_fresh_slot(tmp_path):
    out = feed(client(make(tmp_path)), session("B"))
    assert out["arm"] == "B"
    last = out["items"][-1]
    assert last["reason"] == "近期探索" and last["id"] in range(N - 11, N - 21, -1)
    assert len({i["id"] for i in out["items"]}) == 10


def test_bandit_prefers_clicked_explore_slot(tmp_path):
    with closing(connect(tmp_path)) as db:
        rows = [(f"{k}{a}", "s", "B", a, 10, 1, 0, 1, 1 if a == 5 else None) for a in (5, 6) for k in range(10)]
        db.executemany("INSERT INTO slots VALUES (?,?,?,?,?,?,?,?,?)", rows)
        assert bandit(db, [5, 6], np.random.default_rng(0)) == 5


def test_events_idempotent_click_implies_impression_and_cross_session(tmp_path):
    room = make(tmp_path)
    c, a, other = client(room), session("A"), session("A", 2000)
    ticket = feed(c, a)["items"][0]["ticket"]
    assert event(c, a, ticket, "click").status_code == 200  # 點擊先到
    with closing(sqlite3.connect(room.db)) as db:
        first = db.execute("SELECT shown,clicked FROM slots WHERE ticket=?", (ticket,)).fetchone()
    assert None not in first
    assert event(c, a, ticket, "click").status_code == 200
    assert event(c, a, ticket, "impression").status_code == 200
    with closing(sqlite3.connect(room.db)) as db:
        assert db.execute("SELECT shown,clicked FROM slots WHERE ticket=?", (ticket,)).fetchone() == first
    assert event(c, other, ticket, "click").status_code == 404
    assert event(c, a, "f" * 32, "click").status_code == 404
    assert event(c, a, ticket, "share").status_code == 422
    assert c.post("/discover/feed", json={"session": "bad"}).status_code == 422


def test_read_articles_excluded_and_stats(tmp_path):
    c, a = client(make(tmp_path)), session("A")
    items = feed(c, a)["items"]
    event(c, a, items[1]["ticket"], "impression")
    event(c, a, items[0]["ticket"], "click")
    again = feed(c, a)["items"]
    assert items[0]["id"] not in [i["id"] for i in again]
    assert {i["reason"] for i in again} == {"近期閱讀主題"}
    [stats] = c.get("/discover/stats").json()
    assert stats == dict(arm="A", sessions=1, impressions=2, clicks=1, ctr=.5, exploration=0)


def test_b_arm_uses_collaborative_tower_and_new_articles(tmp_path):
    room = make(tmp_path, tower=True)
    assert room.mode == "測試塔" and room.tower is not None
    c, b, peer = client(room), session("B"), session("A", 3000)
    for s in (peer, b):
        item = feed(c, s)["items"][0]
        event(c, s, item["ticket"], "click")
    peer_item = feed(c, peer)["items"][0]
    event(c, peer, peer_item["ticket"], "click")
    out = feed(c, b)
    assert out["items"][0]["reason"] == "近期閱讀主題＋共同閱讀＋雙塔"
    with closing(sqlite3.connect(room.db)) as db, db:
        db.execute("INSERT INTO additions VALUES (?,?,?,?,?)",
                   (N, "本機快訊", "新內文", "2099-01-01", VECS[0].tobytes()))
    fresh = feed(c, session("A", 4000))["items"][0]
    assert (fresh["id"], fresh["source"]) == (N, "本機新稿")
    assert len(room.tower.embeddings) == len(room.vectors) == N + 1


def test_demo_uses_same_catalog_as_random_baseline(tmp_path, monkeypatch):
    from evaluation import reading

    room = make(tmp_path)
    room.vectors = np.vstack((VECS, VECS[0]))
    articles = pd.DataFrame({"id": range(N), "desks": [["科技"]] * N})

    def train_original_only(vectors, sessions):
        np.testing.assert_array_equal(vectors, VECS)
        return np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)

    monkeypatch.setattr(reading, "train", train_original_only)
    reading.fit(room, articles, True, np.random.default_rng(0))


def test_newest_tower_and_digest_fallback(tmp_path):
    make(tmp_path, tower=True)
    np.savez(tmp_path / "tower-20300101.npz", digest="other bundle")
    assert make(tmp_path).tower is None


def test_both_projections_train_and_find_neighbors():
    pytest.importorskip("torch")
    from newsbrief.personal import train
    u, i = train(VECS, [[0, 1, 2], [3, 4, 5]], epochs=1)
    assert u.shape == i.shape == (4, 64)
    assert np.isfinite(u).all() and np.isfinite(i).all()
    assert len(TowerIndex(VECS, u, i).search(VECS[0], 3)) == 3
