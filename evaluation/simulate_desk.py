"""模擬編輯部的使用紀錄。用途有兩個：展示儀表板，以及替監控器考試。

這些不是真實使用成果，畫面和檔名都會標「模擬」。句子取自 AI 題庫，系統的答案照新考卷的對照表抽籤，
所以平常的水準和考試時一樣。監控器的考法是：先讓一切正常，再故意弄壞一件事，看它多久發現。

執行：python -m evaluation.simulate_desk demo --days 56    產生示範紀錄到 .runtime/demo
     python -m evaluation.simulate_desk exam               替監控器考試，成績存到 results/monitor.json
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median

from newsbrief.config import ROOT, RUNTIME
from newsbrief.dashboard import SIMULATED
from newsbrief.judge import VERDICTS
from newsbrief.ledger import Ledger
from newsbrief.monitor import BASE, CHECKS, RECENT, RED, YELLOW, inspect, load, settle
from newsbrief.sources import SITES
from .eval_claims import questions

TAIPEI = timezone(timedelta(hours=8))
EXAM = json.loads((ROOT / "results/claims/desk-fresh.json").read_text(encoding="utf8"))["正式"]["對照表"]
WORSE = [[24, 2, 4], [2, 13, 2], [7, 7, 13]]                  # 模型變差：錯誤支持變成平常的三倍（9/44）
HOSTS = [h for h, s in SITES.items() if s.kind == "official"]
FEED_ROWS = ["openai.com RSS", "blog.google RSS", "deepmind.google RSS"]
NEWCOMERS = ("Microsoft", "Meta", "Nvidia", "Mistral")         # 記者會問、但目前沒有收錄的公司
QUESTIONS = [(r["claim"], r["label"]) for split in ("dev", "held", "fresh") for r in questions(split)]


class World:
    """一個編輯部的模擬。fault 是要弄壞的東西，從 broken_at 開始生效。"""

    def __init__(self, seed, start, days, fault=None, broken_at=None, per_day=40, growth=0.0):
        self.dice, self.fault, self.broken_at = random.Random(seed), fault, broken_at
        self.runs, self.pages, self.answers, self.number = [], [], [], 0
        for hour in range(days * 24):
            now = start + timedelta(hours=hour)
            self.collect(now)
            local = now.astimezone(TAIPEI)
            if 9 <= local.hour < 22:                           # 上班時間才有人查，週末少很多
                busy = per_day / 13 * (0.25 if local.weekday() >= 5 else 1) * (1 + growth * hour / 24 / 7)
                for _ in range(self.times(busy / 2.5)):        # 每次平均貼 2.5 句
                    self.check(now + timedelta(minutes=self.dice.random() * 55))

    def times(self, mean):
        """平均會發生 mean 次的事，這次發生幾次（卜瓦松分布）。"""
        n, chance = 0, self.dice.expovariate(1)
        while chance < mean:
            n, chance = n + 1, chance + self.dice.expovariate(1)
        return n

    def broken(self, now, fault):
        return self.fault == fault and now >= self.broken_at

    def collect(self, now):
        """每小時收一次公告。平常每頁有 2% 會逾時。"""
        for site in HOSTS + FEED_ROWS:
            down = self.broken(now, "來源斷線") and site == "openai.com" or self.broken(now, "清單格式改了") and site == "openai.com RSS"
            pages = 1 if " " in site else 3
            failed = pages if down else sum(self.dice.random() < .02 for _ in range(pages))
            self.runs.append(dict(created=now + timedelta(minutes=7), site=site, pages=pages, failed=failed, added=0))
        if self.broken(now, "網站改版") and not any(p["before"] for p in self.pages):
            self.publish(now, short=True)
        if now.astimezone(TAIPEI).weekday() < 5 and self.dice.random() < 6 / 24:      # 平日一天約 6 份新公告
            self.publish(now)

    def publish(self, now, short=False):
        self.number += 1
        day, body = now.date(), [f"這是第 {self.number} 份模擬公告的第 {i} 段，內容長度和真實公告差不多。" * 2 for i in range(4)]
        if self.broken(now, "日期讀錯"):
            day += timedelta(days=365)
        if self.broken(now, "亂碼"):
            body[0] = "å\x85\xac\x8då\x91\x8a" + body[0]
        if self.broken(now, "廣告混入內文"):
            body.append("Subscribe to our newsletter for product updates and guides.")
        self.pages.append(dict(publisher="OpenAI", url=f"https://openai.com/simulated/{self.number}", title="模擬公告", published=day,
                               first_seen=now, body="\n".join(body)[:120 if short else None], before=900 if short else None))

    def check(self, now):
        self.number += 1
        seconds = self.dice.lognormvariate(0.6, 0.6) * (3 if self.broken(now, "查證變慢") else 1)
        table = WORSE if self.broken(now, "模型變差") else EXAM
        for i in range(self.dice.choice((1, 2, 2, 3, 3, 4))):
            claim, truth = self.dice.choice(QUESTIONS)
            if self.broken(now, "題材大變") and self.dice.random() < .6 or self.dice.random() < .04:
                claim, truth = f"{self.dice.choice(NEWCOMERS)} 將在下個月推出新的人工智慧模型，並且同步調降企業方案的價格。", 1
            verdict = self.dice.choices(VERDICTS, table[truth])[0]
            seen = self.dice.random() < .5                     # 一半的句子有記者覆核，記者偶爾也會看錯
            decision = VERDICTS[truth if self.dice.random() > .03 else self.dice.randrange(3)] if seen else None
            self.answers.append(dict(created=now, seconds=seconds, model="claim" + SIMULATED, id=f"{self.number}-{i}", check_id=str(self.number),
                                     claim=claim, verdict=verdict, document_id=None, decision=decision, review_seconds=self.dice.lognormvariate(2.5, .6)))

    def history(self, now, recent, base):
        """和 Ledger.history 回傳同樣的東西，監控器分不出是模擬的。"""
        cut = lambda rows, key, since: [r for r in rows if since <= r[key] <= now]
        return dict(pages=cut(self.pages, "first_seen", now - recent), runs=cut(self.runs, "created", now - recent - base),
                    answers=cut(self.answers, "created", now - recent - base))


# ── 替監控器考試 ─────────────────────────────────────────

FAULTS = {"來源斷線": ("來源斷線",), "清單格式改了": ("來源斷線",), "網站改版": ("網站改版",), "日期讀錯": ("日期不合理",), "亂碼": ("內文異常",),
          "廣告混入內文": ("內文異常",), "題材大變": ("答案比例變了", "稿件變了"), "模型變差": ("錯誤支持變多", "記者常不同意"), "查證變慢": ("查證變慢",)}


def exam(seeds, normal, first, step=1, watch=14):
    """弄壞之後最多看 14 天，每小時檢查一次。沒弄壞的世界也要看，才知道會不會亂叫。

    規則是看著 1000 開頭的亂數種子調的，正式成績用沒看過的 2000 開頭，和模型的新考卷是同樣的道理。
    """
    start = datetime(2026, 10, 5, 0, 30, tzinfo=timezone.utc)                       # 星期一
    broken_at, out = start + timedelta(days=42), {}
    for fault, expected in FAULTS.items():
        hours, which = [], Counter()
        for seed in range(seeds):
            world = World(first + seed, start, 42 + watch, fault, broken_at + timedelta(hours=random.Random(seed).randrange(48)))
            for h in range(step, watch * 24 + 1, step):
                now = world.broken_at + timedelta(hours=h)
                lit = [r["name"] for r in inspect(load(world, now)) if r["level"] in (YELLOW, RED) and r["name"] in expected]
                if lit:
                    hours.append(h)
                    which.update(lit)
                    break
        out[fault] = dict(發現=len(hours), 次數=seeds, 發現時間中位數小時=median(hours) if hours else None, 最慢小時=max(hours, default=None), 哪個警報=dict(which))
        print(fault, out[fault], flush=True)
    false, red, days = defaultdict(int), 0, 0
    for seed in range(normal):
        world, burning = World(first + 500 + seed, start, 35 + 28), set()
        for h in range(0, 28 * 24, step):
            results = inspect(load(world, start + timedelta(days=35, hours=h)))
            lit = {r["name"] for r in results if r["level"] in (YELLOW, RED)}
            for name in lit - burning:                                              # 只數新亮的，持續亮著不重複數
                false[name] += 1
                red += any(r["name"] == name and r["level"] == RED for r in results)
            burning = lit
        days += 28
    quiet = dict(觀察天數=days, 誤報次數=sum(false.values()), 其中紅燈=red, 平均幾天誤報一次=round(days / sum(false.values()), 1) if false else None, 哪個警報=dict(false))
    print("一切正常時", quiet, flush=True)
    return dict(說明="模擬資料，不是真實使用成果", 每幾小時檢查一次=step, 弄壞後的結果=out, 一切正常時=quiet)


# ── 產生示範紀錄 ─────────────────────────────────────────

def demo(days, folder, now, fault=None):
    """寫進真正的紀錄本，所以儀表板、Power BI 走的是和正式環境一樣的路。公告用真的，使用紀錄是模擬的。"""
    if (folder / "ledger.duckdb").exists():
        raise SystemExit(f"{folder} 已經有紀錄本。為了不蓋掉任何紀錄，請用 --out 換一個資料夾。")
    start = (now - timedelta(days=days)).replace(minute=30, second=0, microsecond=0)
    world = World(7, start, days, fault, now - timedelta(hours=26), per_day=22, growth=0.12)
    folder.mkdir(parents=True, exist_ok=True)
    book = Ledger(folder / "ledger.duckdb")
    late = lambda rows: [r for r in rows if r["created"] <= now]
    answers = late(world.answers)
    checks = {r["check_id"]: (r["check_id"], r["created"], r["created"].date(), r["model"], r["seconds"]) for r in answers}
    if (RUNTIME / "ledger.duckdb").exists():
        with book.connect() as db:
            db.executemany("INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                           [tuple(r.values()) for r in Ledger(RUNTIME / "ledger.duckdb")._rows("SELECT * FROM documents")])
    with book.connect() as db:
        db.executemany("INSERT INTO checks VALUES (?, ?, ?, ?, ?)", list(checks.values()))
        db.executemany("INSERT INTO verdicts VALUES (?, ?, ?, ?, ?, 0, 0, '模擬', NULL, NULL)",
                       [(r["id"], r["check_id"], int(r["id"].split("-")[1]), r["claim"], r["verdict"]) for r in answers])
        db.executemany("INSERT INTO reviews VALUES (?, ?, ?, ?, '', ?)",
                       [("r" + r["id"], r["id"], r["created"], r["decision"], r["review_seconds"]) for r in answers if r["decision"]])
        db.executemany("INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)",
                       [(str(i), r["created"], r["site"], r["pages"], r["failed"], r["added"]) for i, r in enumerate(late(world.runs))])
    settle(book, inspect(load(book, now)), now)
    print(f"{folder}：{len(checks)} 次查證、{len(answers)} 句，都是模擬的")
    return book


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", choices=["demo", "exam"])
    p.add_argument("--days", type=int, default=56)
    p.add_argument("--fault", choices=FAULTS, help="示範紀錄裡從昨天開始壞掉的東西")
    p.add_argument("--out", default=RUNTIME / "demo")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--normal", type=int, default=50)
    p.add_argument("--first-seed", type=int, default=2000)
    args = p.parse_args()
    if args.part == "demo":
        demo(args.days, Path(args.out), datetime.now(timezone.utc), args.fault)
    else:
        report = exam(args.seeds, args.normal, args.first_seed) | dict(檢查項目=[c.name for c in CHECKS], 最近幾天=RECENT.days, 往前比幾天=BASE.days)
        (ROOT / "results/monitor.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf8")
