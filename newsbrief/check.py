"""查證台：把「拆主張 → 找原文 → 判斷關係 → 存檔」四步接起來。

執行：python -m newsbrief.check "Anthropic 宣布全面禁止 AI 模型訓練。" --topic "Anthropic 限制 AI 研究"
"""
import argparse
import re
import time
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from threading import Lock

from .claims import extract
from .evidence import EvidenceIndex, MultilingualEmbedder, sentences
from .judge import SUPPORTED, UNKNOWN, Judge, ClaimModel
from .ledger import Ledger

TAIPEI = timezone(timedelta(hours=8))
LONG = 90                 # 一句超過這麼多字，就再縮小到關鍵的分句。中文公告常常一句寫兩百字


def clauses(line):
    """長句的每個分句，以及每兩個相鄰的分句。都是原文裡連續的一段，才能直接標在畫面上。"""
    parts = re.findall(r"[^，；]+[，；]?", line)
    return parts + ["".join(two) for two in zip(parts, parts[1:])]


class FactDesk:
    CANDIDATES = 10       # 每句主張拿幾段原文給模型精讀
    TRUST = 600           # 索引最多信任十分鐘。背景更新停擺時，寧可讓記者等，也不要拿過期的公告回答

    def __init__(self, ledger=None, embedder=None, model=None):
        self.ledger = ledger or Ledger()
        self.embedder = embedder or MultilingualEmbedder(ledger=self.ledger)
        self.judge = Judge(model or ClaimModel(), self.embedder)
        self.version = self.judge.model.settings["version"]
        self.seen, self.index, self.building = None, None, Lock()
        self.embedder.encode(["暖機"], "query: ")     # 模型第一次執行比較慢，先跑掉，不要讓第一位記者等
        self.refresh()

    def refresh(self):
        """公告有新增或改版才重建索引。網頁服務在背景呼叫：建好才換上去，重建期間照樣用舊的查。"""
        with self.building:                  # 同時有兩個人要更新時，後到的等前面做完，不要重複計算
            now, documents = time.monotonic(), self.ledger.documents()
            current = tuple(d["id"] for d in documents)
            if current != self.seen:
                self.index, self.seen = EvidenceIndex(documents, self.embedder), current
            self.checked = now

    def _quote(self, result):
        """在段落裡指出最關鍵的那一句，記者不用自己讀完整段。證據不足時不指，免得被當成證據。"""
        if result.verdict == UNKNOWN:
            return ""

        def best(options):                    # 每一句都附上公告標題，單獨一句模型會看不懂
            scores = self.judge.model([(replace(result.passage, text=x).context, result.about) for x in options])
            return options[int(scores[:, 0 if result.verdict == SUPPORTED else 2].argmax())]

        lines = sentences(result.passage.text)
        line = best(lines) if len(lines) > 1 else lines[0]
        return best(clauses(line)).strip() if len(line) > LONG and re.search("[，；]", line) else line

    @staticmethod
    def _source(passage, as_of):
        d = passage.document
        seen = d["first_seen"].astimezone(TAIPEI)
        return dict(document_id=d["id"], title=d["title"], publisher=d["publisher"], url=d["url"], version=d["version"],
                    published=str(d["published"]), first_seen=seen.isoformat(timespec="minutes"),
                    # 網頁可能在發布後改過。抓取日晚於查詢日時，要提醒記者當時的內容不一定相同
                    late=seen.date() > as_of, text=passage.text)

    def run(self, text, topic="", as_of=None):
        start, as_of = time.perf_counter(), as_of or datetime.now(TAIPEI).date()
        if time.monotonic() - self.checked > self.TRUST:
            self.refresh()
        index = self.index                   # 背景隨時可能換上新索引，同一次查證從頭到尾用同一份
        claims, skipped = extract(text, topic)
        rows = []
        for claim in claims:
            hits = index.search(claim.text, as_of, self.CANDIDATES, topic, about=claim.about)
            result = self.judge(claim, hits)
            row = dict(claim=claim.text, original=claim.original, verdict=result.verdict, reason=result.reason,
                       support=round(result.support, 4), refute=round(result.refute, 4), evidence=None, more=[], media=None)
            if result.passage:
                row["evidence"] = self._source(result.passage, as_of) | dict(quote=self._quote(result))
                row["more"] = [self._source(p, as_of) for p in result.more]
                row |= dict(document_id=row["evidence"]["document_id"], passage=result.passage.text)
            if result.verdict != SUPPORTED:      # 官方沒說、媒體有報，是記者最該追的線索
                media = index.search(claim.text, as_of, 1, topic, "media", claim.about)
                if media:
                    row["media"] = self._source(media[0][0], as_of)
            rows.append(row)
        seconds = round(time.perf_counter() - start, 3)
        check = self.ledger.record(as_of, self.version, seconds, rows)
        return dict(id=check, as_of=str(as_of), model=self.version, seconds=seconds, documents=len(index.full), claims=rows,
                    skipped=[dict(original=s.original, reason=s.reason) for s in skipped])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text")
    p.add_argument("--topic", default="", help="稿件標題，幫助找到對的公告")
    p.add_argument("--as-of", type=date.fromisoformat, help="只用這天以前發布的公告，格式 2026-12-26")
    args = p.parse_args()
    report = FactDesk().run(args.text, args.topic, args.as_of)
    for row in report["claims"]:
        print(f"\n【{row['verdict']}】{row['claim']}\n  {row['reason']}（支持 {row['support']:.2f}／矛盾 {row['refute']:.2f}）")
        if row["evidence"]:
            e = row["evidence"]
            print(f"  {'原文：' + e['quote'] if e['quote'] else '下面是最接近的公告，不算證據'}\n  出處：{e['publisher']}，{e['published']} 發布，第 {e['version']} 版　{e['url']}")
        if row["media"]:
            print(f"  媒體線索：{row['media']['title']}　{row['media']['url']}")
    for row in report["skipped"]:
        print(f"\n【沒有查】{row['original']}\n  {row['reason']}")
    print(f"\n用了 {report['documents']} 份公告，{report['seconds']} 秒。系統只比對原文，刊登前仍要由記者確認。")
