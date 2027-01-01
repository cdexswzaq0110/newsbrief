"""本機閱讀實驗。只記錄明確加入實驗的匿名工作階段，和編輯查核分開。"""
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import logging
import os
from pathlib import Path
import sqlite3
import time
from zipfile import BadZipFile
from threading import Lock
from uuid import uuid4

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .personal import TowerIndex, factorize, interactions, profile, unit, hybrid_scores
from .recommend import normalized

router = APIRouter()
SCHEMA = """
CREATE TABLE IF NOT EXISTS slots (
    ticket TEXT PRIMARY KEY, session TEXT NOT NULL, arm TEXT NOT NULL,
    article INTEGER NOT NULL, position INTEGER NOT NULL, explore INTEGER NOT NULL,
    served REAL NOT NULL, shown REAL, clicked REAL
);
CREATE INDEX IF NOT EXISTS sessions ON slots(session,clicked);
CREATE TABLE IF NOT EXISTS additions (
    id INTEGER PRIMARY KEY, title TEXT UNIQUE NOT NULL, body TEXT NOT NULL,
    published TEXT NOT NULL, vector BLOB NOT NULL
);
"""


def group(session):
    return "AB"[sha256(session.encode()).digest()[0] % 2]


def histories(db):
    rows = defaultdict(list)
    for session, article in db.execute("SELECT session,article FROM slots WHERE clicked IS NOT NULL ORDER BY clicked,rowid"):
        rows[session].append(article)
    return rows


def bandit(db, ids, rng):
    """Thompson sampling：只計 B 組實際顯示過的探索格。"""
    counts = dict((i, (hits, n-hits)) for i, hits, n in db.execute(
        "SELECT article,count(clicked),count(*) FROM slots WHERE explore AND shown IS NOT NULL GROUP BY article"))
    return max(ids, key=lambda i: rng.beta(1+counts.get(i, (0, 0))[0], 1+counts.get(i, (0, 0))[1]))


def connect(folder):
    folder.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(folder / "events.sqlite")
    db.executescript(SCHEMA)
    return db


def model_path(folder):
    stem = "demo" if os.getenv("NEWS_DEMO_TOWER") == "1" else "tower"
    return max(folder.glob(stem + "-*.npz"), default=folder / (stem + ".npz"))


class ReadingRoom:
    def __init__(self, r, folder):
        self.folder = folder
        self.lock = Lock()
        self.vectors = r.vectors
        self.articles = [(a.title, str(a.date)[:10], a.body) for a in r.articles.itertuples()]
        self.original = len(self.articles)
        self.tower = None
        self.mode = "內容"
        self.snapshot_until = 0
        path = model_path(folder)
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as model:
                    if str(model["digest"]) != sha256(r.vectors.tobytes()).hexdigest():
                        raise ValueError("版本不符")
                    self.tower = TowerIndex(r.vectors, model["user"], model["item"])
                    self.mode = str(model["source"])
            except (ValueError, KeyError, OSError, RuntimeError, BadZipFile):
                logging.exception("無法載入雙塔，改用內容排序")
        self.latest = sorted(range(self.original), key=lambda i: (self.articles[i][1], i), reverse=True)
        self.db = folder / "events.sqlite"
        with closing(connect(folder)) as db:
            self.refresh(db)

    def refresh(self, db):
        rows = db.execute("SELECT * FROM additions WHERE id>=? ORDER BY id", (len(self.articles),)).fetchall()
        if not rows:
            return
        assert [row[0] for row in rows] == list(range(len(self.articles), len(self.articles)+len(rows)))
        vectors = np.stack([np.frombuffer(row[4], np.float32) for row in rows])
        if self.tower:
            self.tower.add(vectors)
        self.snapshot_until = 0
        self.vectors = np.vstack((self.vectors, vectors))
        self.articles.extend((title, day, body) for _, title, body, day, _ in rows)
        self.latest = sorted(range(len(self.articles)), key=lambda i: (self.articles[i][1], i), reverse=True)

    def peers(self, db, session):
        # 共同閱讀按快照更新。當前會話的短期興趣每次重新讀取。
        if time.monotonic() >= self.snapshot_until:
            rows = histories(db)
            self.users = {key: i for i, key in enumerate(rows)}
            self.matrix = interactions(rows.values(), len(self.vectors))
            self.factors = factorize(self.matrix)
            self.snapshot_until = time.monotonic() + 30
        if session not in self.users:
            return self.matrix
        return self.matrix[np.arange(self.matrix.shape[0]) != self.users[session]]

    def rank(self, db, session, arm):
        history = [row[0] for row in db.execute(
            "SELECT article FROM slots WHERE session=? AND clicked IS NOT NULL ORDER BY clicked,rowid", (session,))]
        seen = set(history)
        latest = [i for i in self.latest if i not in seen]
        if not history or not latest:
            return latest, latest, "近期報導"
        query = profile(self.vectors, history)
        score = self.vectors @ unit(query)
        reason = "近期閱讀主題"
        if arm == "B":
            matrix = self.peers(db, session)
            score = hybrid_scores(self.vectors, query, history, matrix, self.factors, self.tower)["hybrid"]
            if matrix.nnz:
                reason += "＋共同閱讀"
            if self.tower:
                reason += "＋雙塔"
        return sorted(latest, key=lambda i: -score[i]), latest, reason

    def feed(self, session, rng):
        arm = group(session)
        with self.lock, closing(sqlite3.connect(self.db)) as db, db:
            self.refresh(db)
            ranked, latest, reason = self.rank(db, session, arm)
            ids, titles = [], set()
            for i in ranked:
                key = normalized(self.articles[i][0])
                if key not in titles:
                    ids.append(i)
                    titles.add(key)
                if len(ids) == 10:
                    break
            explore = None
            if arm == "B" and len(ids) == 10:
                fresh = [i for i in latest[:30] if normalized(self.articles[i][0]) not in titles]
                if fresh:
                    explore = bandit(db, fresh, rng)
                    ids[-1] = explore
            items = []
            for pos, i in enumerate(ids, 1):
                ticket = uuid4().hex
                db.execute("INSERT INTO slots VALUES (?,?,?,?,?,?,?,NULL,NULL)",
                           (ticket, session, arm, i, pos, i == explore, time.time()))
                title, day, body = self.articles[i]
                items.append(dict(id=i, title=title, date=day, body=body, ticket=ticket,
                                  reason="近期探索" if i == explore else reason,
                                  source="中文維基新聞" if i < self.original else "本機新稿"))
            return dict(arm=arm, mode=self.mode, items=items)


class Reader(BaseModel):
    session: str = Field(pattern="^[0-9a-f]{32}$")


class Event(Reader):
    ticket: str = Field(pattern="^[0-9a-f]{32}$")
    kind: str = Field(pattern="^(impression|click)$")


def record(db, event):
    now = time.time()
    # 快速點擊可能比曝光請求早到。點擊本身也能證明看過這個版位。
    clicked = now if event.kind == "click" else None
    updated = db.execute("""UPDATE slots SET shown=coalesce(shown,?),clicked=coalesce(clicked,?)
                            WHERE ticket=? AND session=?""", (now, clicked, event.ticket, event.session))
    return bool(updated.rowcount)


def summary(db):
    rows = db.execute("""SELECT arm,count(distinct session),count(shown),count(clicked),
                      sum(CASE WHEN explore THEN 1 ELSE 0 END)
                      FROM slots WHERE shown IS NOT NULL GROUP BY arm ORDER BY arm""")
    return [dict(arm=arm, sessions=n, impressions=shown, clicks=clicked, ctr=clicked/shown, exploration=extra)
            for arm, n, shown, clicked, extra in rows]


def room(request):
    return request.app.state.reading_room()


@router.get("/discover", include_in_schema=False)
def discover():
    return FileResponse(Path(__file__).with_name("discover.html"))


@router.post("/discover/feed")
def feed(reader: Reader, request: Request):
    return room(request).feed(reader.session, np.random.default_rng())


@router.post("/discover/event")
def track(event: Event, request: Request):
    with closing(sqlite3.connect(room(request).db)) as db, db:
        if not record(db, event):
            raise HTTPException(404, "找不到這筆推薦")
    return {"ok": True}


@router.get("/discover/stats")
def stats(request: Request):
    with closing(sqlite3.connect(room(request).db)) as db:
        return summary(db)
