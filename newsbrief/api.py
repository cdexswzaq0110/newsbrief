"""編輯部用的網頁服務：首頁是查證台，/archive 是舊聞背景。

不接受使用者給的下載網址，來源只能從 sources.SITES 白名單抓。
舊聞背景不保存查詢原文；查證台會保存拆出來的主張，因為記者要回頭覆核。
"""
import logging
import os
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Annotated, Literal

import duckdb
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from .config import CLAIM_MODEL, MULTILINGUAL_MODEL, RUNTIME
from .dashboard import summary
from .discovery import ReadingRoom, router as discovery_router
from .feeds import read_cache, refresh, SOURCES
from .ledger import Ledger
from .pipeline import NewsBrief
from .recommend import recommend

LOG = RUNTIME / "desk.duckdb"
BUNDLE = Path(os.getenv("NEWS_BUNDLE", RUNTIME / "releases/v1"))
lock = Lock()


def repeat(work, seconds, stop):
    """在背景定時做一件事。失敗就記下來，下次再試，不影響正在查證的人。"""
    while True:
        try:
            work()
        except Exception:
            logging.exception("背景工作失敗：%s", work.__qualname__)
        if stop.wait(seconds):
            return


def open_fact_desk():
    """版本包裡有查證模型就用它，否則用 models/ 裡的。都沒有的話，舊聞背景仍然可以用。"""
    packed = (BUNDLE / "claim").exists()
    judge, finder = (BUNDLE / "claim", BUNDLE / "e5") if packed else (CLAIM_MODEL, MULTILINGUAL_MODEL)
    if not (judge / "decision.json").exists():
        logging.warning("找不到查證模型 %s，查證台停用", judge)
        return None
    from .check import FactDesk
    from .evidence import MultilingualEmbedder
    from .judge import ClaimModel
    return FactDesk(app.state.ledger, MultilingualEmbedder(finder, app.state.ledger), ClaimModel(judge))


@asynccontextmanager
async def lifespan(app):
    app.state.model = NewsBrief(bundle=BUNDLE)

    # 舊聞與查證使用者不必載入閱讀實驗的模型或建立事件庫。
    init_lock = Lock()

    def reading_room():
        with init_lock:
            if app.state.discovery is None:
                app.state.discovery = ReadingRoom(app.state.model.retriever, RUNTIME / "discovery" / BUNDLE.name)
            return app.state.discovery

    app.state.discovery = None
    app.state.reading_room = reading_room
    RUNTIME.mkdir(parents=True, exist_ok=True)
    app.state.ledger = Ledger()
    app.state.facts = open_fact_desk()
    with duckdb.connect(str(LOG)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS queries (
            id VARCHAR PRIMARY KEY, created TIMESTAMP DEFAULT now(), version VARCHAR,
            desk VARCHAR, latency_ms DOUBLE, similarity DOUBLE, n_points INT, action VARCHAR)""")
    stop, jobs = Event(), []
    if app.state.facts:                                # 每分鐘看有沒有新公告。在背景建索引，記者按下按鈕時不用等
        jobs.append((app.state.facts.refresh, 60))
    if os.getenv("NEWS_AUTO_FEEDS") == "1":            # Kubernetes 的線索更新由 CronJob 負責，單機才選用此排程
        jobs.append((refresh, 900))
    for work, seconds in jobs:                         # daemon：關閉服務時不必等它做完，沒存好的下次重做
        Thread(target=repeat, args=(work, seconds, stop), daemon=True).start()
    try:
        yield
    finally:
        stop.set()


app = FastAPI(title="NewsBrief", lifespan=lifespan)
app.include_router(discovery_router)


class Query(BaseModel):
    lead: str = Field(min_length=1, max_length=300)
    today: date | None = None

    @field_validator("lead")
    @classmethod
    def check(cls, text):
        if not text.strip():
            raise ValueError("請輸入新聞線索")
        return text.strip()


ArticleId = Annotated[int, Field(strict=True, ge=0)]


class Recommendation(BaseModel):
    article_id: ArticleId | None = None
    title: str | None = Field(default=None, min_length=1, max_length=300)
    limit: int = Field(default=5, strict=True, ge=1, le=10)
    exclude_ids: list[ArticleId] = Field(default_factory=list, max_length=100)

    @field_validator("title", mode="before")
    @classmethod
    def trim(cls, value):
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def one_source(self):
        if (self.article_id is None) == (self.title is None):
            raise ValueError("請指定一篇文章或輸入標題")
        return self


class Feedback(BaseModel):
    request_id: str = Field(pattern="^[a-f0-9]{12}$")
    action: Literal["採用", "修改後採用", "不採用"]


class Draft(BaseModel):
    text: str = Field(min_length=1, max_length=3000)
    topic: str = Field(default="", max_length=120)
    as_of: date | None = None

    @field_validator("text")
    @classmethod
    def check(cls, text):
        if not text.strip():
            raise ValueError("請貼上要查證的文字")
        return text.strip()


class Batch(BaseModel):
    instances: list[Draft] = Field(min_length=1, max_length=10)


class Review(BaseModel):
    verdict_id: str = Field(pattern="^[a-f0-9]{12}$")
    decision: Literal["支持", "矛盾", "證據不足"]
    note: str = Field(default="", max_length=500)
    seconds: float | None = Field(default=None, ge=0, le=86400)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(Path(__file__).with_name("check.html"))


@app.get("/archive", include_in_schema=False)
def archive():
    return FileResponse(Path(__file__).with_name("desk.html"))


@app.get("/health")
def health():
    data = app.state.model.retriever.articles
    facts = app.state.facts
    return {"ready": True, "version": BUNDLE.name, "last_date": str(data.date.max())[:10], "articles": len(data),
            "fact_model": facts and facts.version, "documents": facts and len(facts.index.full), "ledger": app.state.ledger.name}


@app.post("/check")
def check(draft: Draft):
    if app.state.facts is None:
        raise HTTPException(503, "這台電腦沒有安裝查證模型")
    with lock:
        return app.state.facts.run(draft.text, draft.topic.strip(), draft.as_of)


@app.post("/predict")
def predict(batch: Batch):
    """Vertex AI 規定的格式：一次送好幾篇，照原本的順序回傳。所以同一個映像檔可以直接掛上 Vertex AI。"""
    return {"predictions": [check(draft) for draft in batch.instances]}


@app.post("/review")
def review(item: Review):
    if not app.state.ledger.review(item.verdict_id, item.decision, item.note.strip(), item.seconds):
        raise HTTPException(404, "沒有這筆判定")
    return {"decision": item.decision}


@app.get("/documents")
def documents():
    """目前收錄的公告。不含全文，只有來源、日期、版本，方便核對收了哪些。"""
    rows = app.state.ledger.documents()
    return [{k: row[k] for k in ("publisher", "kind", "title", "url", "published", "version", "first_seen")} for row in rows]


@app.get("/scoreboard")
def scoreboard():
    """系統判定和記者決定的對照，以及最近的查證紀錄。"""
    return app.state.ledger.scoreboard() | {"recent": app.state.ledger.recent(20)}


@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse(Path(__file__).with_name("dashboard.html"))


@app.get("/summary")
def summarize():
    """總覽頁的數字：燈號、四個指標、八週走勢、要處理的事。"""
    return summary(app.state.ledger)


@app.get("/leads")
def leads():
    data = read_cache()
    for source in SOURCES:
        info = data.setdefault(source, dict(items=[], fetched=None, failed=True))
        stamp = info["fetched"]
        info["stale"] = not stamp or datetime.now(timezone.utc) - datetime.fromisoformat(stamp) > timedelta(minutes=45)
    return data


@app.post("/brief")
def brief(query: Query):
    with lock:
        day = query.today or datetime.now(timezone(timedelta(hours=8))).date()
        result = app.state.model.run(query.lead, today=day)
        scores = [a["similarity"] for a in result["articles"]]
        with duckdb.connect(str(LOG)) as db:
            db.execute("""INSERT INTO queries (id, version, desk, latency_ms, similarity, n_points)
                          VALUES (?, ?, ?, ?, ?, ?)""",
                       [result["request_id"], BUNDLE.name, result["desks"][0]["name"], result["seconds"] * 1000,
                        max(scores, default=None), len(result["points"])])
        return result


@app.post("/recommend")
def related(query: Recommendation):
    r = app.state.model.retriever
    if query.article_id is not None and query.article_id >= len(r.articles):
        raise HTTPException(404, "找不到指定文章")
    with lock:
        return {"items": recommend(r, **query.model_dump()), "version": BUNDLE.name}


@app.post("/feedback")
def feedback(item: Feedback):
    with lock, duckdb.connect(str(LOG)) as db:
        found = db.execute("UPDATE queries SET action=? WHERE id=? RETURNING id",
                           [item.action, item.request_id]).fetchone()
    if not found:
        raise HTTPException(404, "沒有這筆查詢")
    return {"action": item.action}


@app.get("/metrics")
def metrics():
    sql = Path(__file__).with_name("metrics.sql").read_text(encoding="utf8")
    with lock, duckdb.connect(str(LOG)) as db:
        cursor = db.execute(sql)
        fields = [col[0] for col in cursor.description]
        return [dict(zip(fields, row)) for row in cursor.fetchall()]
