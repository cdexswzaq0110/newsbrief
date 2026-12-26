"""單一進程的本機編輯台。服務不接受下載網址，不保存查詢原文。"""
import asyncio
import logging
import os
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Literal

import duckdb
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from .config import RUNTIME
from .feeds import read_cache, refresh, SOURCES
from .pipeline import NewsBrief

LOG = RUNTIME / "desk.duckdb"
BUNDLE = Path(os.getenv("NEWS_BUNDLE", RUNTIME / "releases/v1"))
lock = Lock()


async def poll_feeds():
    while True:
        try:
            await asyncio.to_thread(refresh)
        except (OSError, ValueError):
            logging.exception("無法更新線索快取")
        await asyncio.sleep(900)


@asynccontextmanager
async def lifespan(app):
    app.state.model = NewsBrief(bundle=BUNDLE)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(LOG)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS queries (
            id VARCHAR PRIMARY KEY, created TIMESTAMP DEFAULT now(), version VARCHAR,
            desk VARCHAR, latency_ms DOUBLE, similarity DOUBLE, n_points INT, action VARCHAR)""")
    # Kubernetes 的更新由 CronJob 負責，單機才選用此排程。
    task = asyncio.create_task(poll_feeds()) if os.getenv("NEWS_AUTO_FEEDS") == "1" else None
    try:
        yield
    finally:
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


app = FastAPI(title="NewsBrief", lifespan=lifespan)


class Query(BaseModel):
    lead: str = Field(min_length=1, max_length=300)
    today: date | None = None

    @field_validator("lead")
    @classmethod
    def check(cls, text):
        if not text.strip():
            raise ValueError("請輸入新聞線索")
        return text.strip()


class Feedback(BaseModel):
    request_id: str = Field(pattern="^[a-f0-9]{12}$")
    action: Literal["採用", "修改後採用", "不採用"]


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(Path(__file__).with_name("desk.html"))


@app.get("/health")
def health():
    data = app.state.model.retriever.articles
    return {"ready": True, "version": BUNDLE.name, "last_date": str(data.date.max())[:10], "articles": len(data)}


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
