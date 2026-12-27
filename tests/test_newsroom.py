"""不用連外、模型或記者資料就能重現的失敗情境。"""
import json
from types import SimpleNamespace
import duckdb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from newsbrief import api, feeds
from newsbrief.release import validate, inspect_bundle
from newsbrief.retrieve import vector_key, Retriever
from evaluation.eval_retrieve import metrics
from evaluation.gate import past_bm25
from newsbrief.retrieve import BM25

ATOM = b"""<feed xmlns="http://www.w3.org/2005/Atom">
<entry><title>test</title><link href="https://news.pts.org.tw/article/1"/>
<updated>2026-04-02T09:00:00+08:00</updated></entry></feed>"""
RSS = b"""<rss><channel><item><title>test</title>
<link>https://www.bbc.com/zhongwen/1?ref=1</link>
<pubDate>Thu, 02 Apr 2026 01:00:00 GMT</pubDate></item></channel></rss>"""


def test_atom_rss_dedup_and_timezone():
    entry = RSS.split(b"<item>")[1].split(b"</item>")[0]
    rows = feeds.parse("BBC 中文", RSS.replace(b"</channel>", b"<item>" + entry + b"</item></channel>"))
    assert len(rows) == 1 and "?" not in rows[0]["url"]
    assert rows[0]["time"] == feeds.parse("公視", ATOM)[0]["time"]


def test_feed_rejects_untrusted_link():
    with pytest.raises(ValueError):
        feeds.parse("公視", ATOM.replace(b"news.pts.org.tw", b"news.pts.org.tw.example.com"))


def test_provider_outage_keeps_last_good_file(tmp_path):
    path = tmp_path / "cache.json"
    original = feeds.refresh(path, lambda url: ATOM if "pts" in url else RSS)
    state = feeds.refresh(path, lambda url: b"oops" if "pts" in url else RSS)
    assert state["公視"]["failed"] and not state["BBC 中文"]["failed"]
    assert state["公視"]["items"] == original["公視"]["items"]
    assert state["公視"]["fetched"] == original["公視"]["fetched"]
    assert state == feeds.read_cache(path)


def test_same_count_changed_order_or_model_invalidates_index(tmp_path):
    for file in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "vocab.txt"):
        (tmp_path / file).write_bytes(b"1")
    key = vector_key(["A", "B"], tmp_path)
    assert key != vector_key(["B", "A"], tmp_path)
    assert key != vector_key(["A", "C"], tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"2")
    assert key != vector_key(["A", "B"], tmp_path)


def test_bad_release_never_loaded(tmp_path):
    files = {name: "incorrect" for name in ("vectors.npy", "classifier.npz", "news.duckdb")}
    for name in files:
        (tmp_path / name).write_bytes(b"corrupt")
    (tmp_path / "manifest.json").write_text(json.dumps({"files": files}))
    with pytest.raises(ValueError, match="校驗"):
        inspect_bundle(tmp_path)


def frame():
    return pd.DataFrame(dict(id=[0, 1, 2], title=["地震", "地震", "地震"], body=["搖晃"]*3,
                             date=pd.to_datetime(["2020-01-01", "2020-01-01", "2021-01-01"])))


def test_no_self_match_and_no_future_news():
    r = Retriever(frame(), np.ones((3, 2)))
    idx, _, _ = r.signals("地震", "2020-01-01", np.ones(2), exclude=0)
    assert idx.tolist() == [1]


def test_vectors_must_match_data():
    vectors = np.zeros((3, 512))
    vectors[:, 0] = 1
    validate(frame(), vectors)
    vectors[0, 0] = np.nan
    with pytest.raises(ValueError):
        validate(frame(), vectors)


def test_recall_is_not_precision():
    recall, mrr, _ = metrics(np.arange(10), np.arange(10), {2, 8, 15, 28})
    assert recall == 0.5 and mrr == pytest.approx(1 / 3)


def test_past_idf_matches_rebuilt_index():
    docs = ["花蓮地震", "地震消息", "未來報導地震"]
    vectorizer = BM25(docs).cv
    query = "花蓮地震"
    tf = vectorizer.transform(docs[:2])
    lengths = np.asarray(tf.sum(axis=1)).ravel()
    scores = past_bm25(tf[:, vectorizer.transform([query]).indices].toarray(), lengths)
    np.testing.assert_allclose(scores, BM25(docs[:2]).scores(query), rtol=1e-5)


def test_feedback_and_privacy(tmp_path, monkeypatch):
    monkeypatch.delenv("NEWS_AUTO_FEEDS", raising=False)
    def run(lead, today):
        return dict(lead=lead, request_id="a"*12, desks=[dict(name="科技")], points=[], articles=[], seconds=0.12)
    fake = SimpleNamespace(run=run, retriever=SimpleNamespace(articles=frame()))
    monkeypatch.setattr(api, "NewsBrief", lambda **kwargs: fake)
    monkeypatch.setattr(api, "open_fact_desk", lambda: None)
    monkeypatch.setattr(api, "LOG", tmp_path / "desk.duckdb")
    monkeypatch.setattr(api, "RUNTIME", tmp_path)
    with TestClient(api.app) as client:
        assert client.get("/health").json()["articles"] == 3
        assert client.post("/brief", json={"lead": "  "}).status_code == 422
        assert client.post("/brief", json={"lead": "甲"*301}).status_code == 422
        assert client.post("/brief", json={"lead": "保密線索"}).status_code == 200
        summary = client.get("/metrics").json()[0]
        assert summary["empty_rate"] == 1 and summary["adoption_rate"] is None
        assert client.post("/feedback", json={"request_id": "b"*12, "action": "採用"}).status_code == 404
        for action in ["採用", "修改後採用"]:
            assert client.post("/feedback", json={"request_id": "a"*12, "action": action}).status_code == 200
        summary = client.get("/metrics").json()[0]
        assert summary["reviewed"] == 1 and summary["revision_rate"] == 1
    with duckdb.connect(str(api.LOG), read_only=True) as db:
        assert "保密線索" not in str(db.execute("select * from queries").fetchall())
