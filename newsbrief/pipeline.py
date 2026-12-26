"""步驟 6：串起整個流程，並記錄每次使用情形。

執行：python -m newsbrief.pipeline "花蓮外海發生規模6.5地震，台北明顯搖晃"
預設直接引用原文句，不讓 LLM 碰事實；加上 --rewrite 才會用 LLM 改寫並逐句查核。
"""
import argparse
import json
import time
import uuid
from datetime import date

import duckdb

from .classify import CHECKLIST, DeskClassifier
from .config import TRACK_DB
from .generate import Writer, pick_evidence
from .retrieve import Retriever
from .verify import RELATIVE_TIME, Verifier

MIN_POINTS, MAX_POINTS = 3, 5


class NewsBrief:
    def __init__(self, rewrite=False, bundle=None):
        if bundle:
            from .release import load_bundle
            self.retriever, self.classifier = load_bundle(bundle)
        else:
            self.retriever = Retriever()
            labelled = self.retriever.articles[self.retriever.articles["desks"].map(len) > 0]
            self.classifier = DeskClassifier(self.retriever.embedder).fit(labelled["title"], labelled["desks"])
        self.embedder = self.retriever.embedder
        self.verifier = Verifier(self.embedder)
        self.writer = Writer() if rewrite else None

    def run(self, lead, today=None, desk=None):
        start = time.perf_counter()
        today = str(today or date.today())
        desks = [(desk, None)] if desk else self.classifier.top(lead)
        hits = self.retriever.search(lead, before=today, k=5)
        evidence = pick_evidence(lead, hits, self.embedder)
        kept, dropped = [], []
        if evidence:
            points = self.writer.write_many([(lead, evidence)])[0] if self.writer else []
            kept, dropped = self.review(points, evidence)
        return {"request_id": uuid.uuid4().hex[:12], "mode": "rewrite" if self.writer else "quote",
                "lead": lead, "today": today,
                "desks": [{"name": d, "confidence": c} for d, c in desks],
                "articles": [{"id": int(h.id), "title": h.title, "date": str(h.date)[:10],
                              "similarity": round(float(h.similarity), 3)} for h in hits.itertuples()],
                "points": kept, "dropped": dropped, "checklist": [c for d, _ in desks for c in CHECKLIST[d]],
                "seconds": round(time.perf_counter() - start, 2)}

    def review(self, points, evidence):
        """逐句查核 LLM 的句子。不足時用原文句補上；沒有用 LLM 時，全部都是原文句。"""
        kept, dropped = [], []
        claims = [c for c, _ in points]
        for claim, (j, v) in zip(claims, self.verifier.attribute(claims, [e.text for e in evidence])):
            if v.ok:
                kept.append({"text": claim, "source": evidence[j].title, "date": evidence[j].date, "by": "LLM"})
            else:
                dropped.append({"text": claim, "reason": v.reason})
        kept = kept[:MAX_POINTS]
        used = {p["source"] for p in kept}  # 每篇報導最多補一句，避免整份都在講同一件事
        for e in evidence:
            if len(kept) >= (MIN_POINTS if points else MAX_POINTS):
                break
            if e.title not in used:
                used.add(e.title)
                kept.append({"text": e.sentence, "source": e.title, "date": e.date, "by": "原文"})
        for p in kept:  # 舊報導裡的「昨天」不是今天的昨天
            words = sorted(set(RELATIVE_TIME.findall(p["text"])))
            p["note"] = f"「{'、'.join(words)}」是以 {p['date']} 為準" if words else ""
        return kept, dropped


def log_run(result, action=None, reason=None):
    """每次使用存一列，之後用 SQL 分析採用率與刪除原因。"""
    with duckdb.connect(str(TRACK_DB)) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS runs(
            request_id TEXT, created_at TIMESTAMP DEFAULT now(), mode TEXT, lead TEXT, desk TEXT, desk_by TEXT,
            article_ids INT[], n_kept INT, n_dropped INT, drop_reasons TEXT[], seconds DOUBLE,
            editor_action TEXT, editor_reason TEXT)""")
        con.execute("""INSERT INTO runs(request_id, mode, lead, desk, desk_by, article_ids, n_kept, n_dropped,
                       drop_reasons, seconds, editor_action, editor_reason) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    [result["request_id"], result["mode"], result["lead"], result["desks"][0]["name"],
                     "系統" if result["desks"][0]["confidence"] is not None else "人工",
                     [a["id"] for a in result["articles"]], len(result["points"]), len(result["dropped"]),
                     [d["reason"].split("：")[0] for d in result["dropped"]], result["seconds"], action, reason])


def show(r):
    desks = "、".join(d["name"] + (f"（{d['confidence']}）" if d["confidence"] is not None else "（人工指定）") for d in r["desks"])
    print(f"\n線索（尚未查證）：{r['lead']}\n類別：{desks}\n\n背景重點")
    if not r["points"]:
        print("  找不到夠相關的舊報導，請人工查找。")
    for i, p in enumerate(r["points"], 1):
        print(f"  {i}. {p['text']}\n     出處：{p['date']}《{p['source']}》｜{p['by']}")
        if p["note"]:
            print(f"     注意：{p['note']}")
    print("\n發稿前要查證")
    for c in r["checklist"]:
        print(f"  □ {c}")
    if r["dropped"]:
        print("\n被查核器刪除的句子")
        for d in r["dropped"]:
            print(f"  ✗ {d['text']}\n     原因：{d['reason']}")
    print(f"\n耗時 {r['seconds']} 秒")


def main():
    ap = argparse.ArgumentParser(description="輸入一句突發線索，產出附出處的背景資料")
    ap.add_argument("lead", nargs="?", help="不填就進入連續輸入模式，模型只載入一次，適合現場示範")
    ap.add_argument("--today", help="假設今天是哪一天（YYYY-MM-DD），只會檢索這天以前的報導")
    ap.add_argument("--desk", choices=list(CHECKLIST), help="人工指定類別")
    ap.add_argument("--rewrite", action="store_true", help="用 LLM 改寫並逐句查核（抽查仍約有 2 成錯誤，僅供實驗）")
    ap.add_argument("--json", action="store_true", help="輸出 JSON")
    ap.add_argument("--ask", action="store_true", help="結束前詢問編輯是否採用，並記錄原因")
    ap.add_argument("--bundle", help="已驗證的離線模型版本目錄")
    args = ap.parse_args()

    app = NewsBrief(args.rewrite, args.bundle)
    if args.lead:
        handle(app, args.lead, args)
        return
    while lead := input("\n輸入線索（直接按 Enter 結束）：").strip():
        handle(app, lead, args)


def handle(app, lead, args):
    result = app.run(lead, args.today, args.desk)
    print(json.dumps(result, ensure_ascii=False, indent=2)) if args.json else show(result)
    action = reason = None
    if args.ask:
        action = {"1": "採用", "2": "修改後採用", "3": "不採用"}.get(input("\n1 採用　2 修改後採用　3 不採用：").strip())
        reason = input("原因（可留空）：").strip() or None
    log_run(result, action, reason)


if __name__ == "__main__":
    main()
