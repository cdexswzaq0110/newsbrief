"""查證紀錄本：公告版本、系統判定、記者覆核。

預設寫進本機的 DuckDB 檔案。設定 NEWS_DATABASE_URL 就改寫 PostgreSQL，程式其他地方都不用改。
為什麼要有兩種：DuckDB 不用架設，適合一個人在自己電腦上用，但同一時間只能有一個程式寫入。
編輯部要多人同時查證、服務要開兩份備援時，就需要 PostgreSQL。
"""
import hashlib
import os
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4

import duckdb

from .config import RUNTIME

SCHEMA = Path(__file__).with_name("ledger.sql")
# 每個網址只取最新一版，而且要在指定日期當天或之前發布
VISIBLE = """SELECT id, url, version, publisher, kind, title, published, first_seen, body FROM (
                 SELECT *, row_number() OVER (PARTITION BY url ORDER BY version DESC) AS newest FROM documents
             ) AS versions WHERE newest = 1 AND published <= ? ORDER BY published DESC, url"""
# answers 這個 view 已經配好記者最後一次的決定，見 ledger.sql
SCOREBOARD = """SELECT verdict, decision, count(*) AS n, avg(review_seconds) AS seconds FROM answers
                WHERE decision IS NOT NULL GROUP BY verdict, decision ORDER BY verdict, decision"""
RECENT = """SELECT v.id, v.claim, v.verdict, v.reason, a.created, d.publisher, d.url, a.decision FROM verdicts AS v
            JOIN answers AS a ON a.id = v.id LEFT JOIN documents AS d ON d.id = v.document_id
            ORDER BY a.created DESC, v.position LIMIT ?"""
# 最近才存的公告版本，以及同一頁上一版的長度。只看每一頁的最新版，修好之後警報才會自己解除
PAGES = """SELECT publisher, url, title, published, first_seen, body, before FROM (
               SELECT *, lag(length(body)) OVER (PARTITION BY url ORDER BY version) AS before,
                      row_number() OVER (PARTITION BY url ORDER BY version DESC) AS newest FROM documents
           ) AS versions WHERE newest = 1 AND first_seen >= ? AND first_seen <= ? ORDER BY first_seen"""


class Ledger:
    def __init__(self, target=None):
        self.target = str(target or os.getenv("NEWS_DATABASE_URL") or RUNTIME / "ledger.duckdb")
        self.postgres = self.target.startswith(("postgres://", "postgresql://"))
        self.lock = Lock()                       # DuckDB 同一時間只讓一個人寫
        if not self.postgres:
            Path(self.target).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            if self.postgres:                    # 網站和排程同時啟動時，讓後到的先等，不要搶著建表
                db.execute("SELECT pg_advisory_xact_lock(1)")
            for statement in SCHEMA.read_text(encoding="utf8").split(";"):
                if statement.strip():
                    db.execute(statement)

    @property
    def name(self):
        return "PostgreSQL" if self.postgres else "DuckDB"

    @contextmanager
    def connect(self):
        """一次操作一個連線。中途出錯就整批取消，不會只寫一半。"""
        if self.postgres:
            import psycopg
            with psycopg.connect(self.target) as db:      # 離開時自動 commit，出錯自動 rollback
                yield db
            return
        with self.lock, duckdb.connect(self.target) as db:
            db.execute("BEGIN")
            try:
                yield db
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise

    def _run(self, db, sql, args=()):
        """值一律用參數傳，不拼進 SQL 字串，這樣輸入內容不會被當成指令執行。"""
        return db.execute(sql.replace("?", "%s") if self.postgres else sql, args)

    def _rows(self, sql, args=()):
        with self.connect() as db:
            cursor = self._run(db, sql, args)
            names = [c[0] for c in cursor.description]
            return [dict(zip(names, row)) for row in cursor.fetchall()]

    def keep(self, document, now=None):
        """存一份公告。內容和最新版相同只更新「最後看到」的時間；不同就存成下一版。回傳是否為新版本。"""
        now = now or datetime.now(timezone.utc)
        key = hashlib.sha256(f"{document.url}\n{document.digest}".encode()).hexdigest()[:16]
        with self.connect() as db:
            if self.postgres:                    # 兩個程式同時存同一頁時，讓後到的先等，版本號才不會撞
                db.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (document.url,))
            last = self._run(db, "SELECT id, version FROM documents WHERE url = ? ORDER BY version DESC LIMIT 1",
                             (document.url,)).fetchone()
            if last and last[0].split("-")[0] == key:
                self._run(db, "UPDATE documents SET last_seen = ? WHERE id = ?", (now, last[0]))
                return False
            version = last[1] + 1 if last else 1
            self._run(db, "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                      (f"{key}-{version}", document.url, version, document.publisher, document.kind, document.title,
                       document.published, now, now, "\n".join(document.paragraphs)))
        return True

    def documents(self, before=None):
        return self._rows(VISIBLE, (before or date.max,))

    def record(self, as_of, model, seconds, verdicts):
        """存一次查證。verdicts 是 dict 清單，存完會補上 id。"""
        check = uuid4().hex[:12]
        with self.connect() as db:
            self._run(db, "INSERT INTO checks VALUES (?, ?, ?, ?, ?)",
                      (check, datetime.now(timezone.utc), as_of, model, seconds))
            for i, v in enumerate(verdicts):
                v["id"] = uuid4().hex[:12]
                self._run(db, "INSERT INTO verdicts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                          (v["id"], check, i, v["claim"], v["verdict"], v["support"], v["refute"], v["reason"],
                           v.get("document_id"), v.get("passage")))
        return check

    def review(self, verdict_id, decision, note="", seconds=None):
        """記者覆核。改主意可以再存一次，舊的決定留著，統計時只看最後一次。"""
        with self.connect() as db:
            if not self._run(db, "SELECT 1 FROM verdicts WHERE id = ?", (verdict_id,)).fetchone():
                return False
            self._run(db, "INSERT INTO reviews VALUES (?, ?, ?, ?, ?, ?)",
                      (uuid4().hex[:12], verdict_id, datetime.now(timezone.utc), decision, note, seconds))
        return True

    def recent(self, limit=50):
        return self._rows(RECENT, (limit,))

    def vectors(self, model):
        """這個模型算過的段落向量：{段落指紋: 位元組}。"""
        with self.connect() as db:
            return dict(self._run(db, "SELECT fingerprint, vector FROM vectors WHERE model = ?", (model,)).fetchall())

    def keep_vectors(self, model, found):
        """一次存很多筆。兩台服務剛好算到同一段時內容一樣，留先存的那一筆就好。"""
        with self.connect() as db:
            self._run(db, """INSERT INTO vectors
                             SELECT CAST(? AS VARCHAR), unnest(CAST(? AS VARCHAR[])), unnest(CAST(? AS BYTEA[]))
                             ON CONFLICT DO NOTHING""", (model, list(found), list(found.values())))

    def log_run(self, sites, now=None):
        """收完一輪公告後記帳。sites 是 {網站: (讀了幾頁, 失敗幾頁, 新版本幾份)}。"""
        now = now or datetime.now(timezone.utc)
        with self.connect() as db:
            for site, (pages, failed, added) in sites.items():
                self._run(db, "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)", (uuid4().hex[:12], now, site, pages, failed, added))

    def history(self, now, recent, base):
        """監控要看的紀錄：最近一段時間新存的公告，以及再往前一段時間的收集和查證紀錄。"""
        span = (now - recent - base, now)
        return dict(pages=self._rows(PAGES, (now - recent, now)),
                    runs=self._rows("SELECT * FROM runs WHERE created >= ? AND created <= ? ORDER BY created", span),
                    answers=self._rows("SELECT * FROM answers WHERE created >= ? AND created <= ? ORDER BY created", span))

    def daily(self, since):
        return self._rows("SELECT * FROM daily WHERE day >= ? ORDER BY day", (since,))

    def alerts(self):
        """還沒解除的警報。"""
        return self._rows("SELECT * FROM open_alerts ORDER BY opened")

    def open_alert(self, name, level, message, now):
        with self.connect() as db:
            self._run(db, "INSERT INTO alerts VALUES (?, ?, ?, ?, ?, NULL)", (uuid4().hex[:12], name, level, message, now))

    def close_alert(self, alert_id, now):
        with self.connect() as db:
            self._run(db, "UPDATE alerts SET closed = ? WHERE id = ?", (now, alert_id))

    def scoreboard(self):
        """系統判定和記者決定的對照。最要緊的數字是錯誤支持率：系統說支持，記者卻說不是。"""
        rows = self._rows(SCOREBOARD)
        total = sum(r["n"] for r in rows)
        wrong = sum(r["n"] for r in rows if r["verdict"] == "支持" and r["decision"] != "支持")
        should_not = sum(r["n"] for r in rows if r["decision"] != "支持")
        timed = [(r["n"], r["seconds"]) for r in rows if r["seconds"] is not None]
        return dict(reviewed=total, agreed=sum(r["n"] for r in rows if r["verdict"] == r["decision"]),
                    false_support=wrong, not_supported=should_not,
                    false_support_rate=round(wrong / should_not, 4) if should_not else None,
                    seconds=round(sum(n * s for n, s in timed) / sum(n for n, _ in timed), 1) if timed else None,
                    detail=rows)
