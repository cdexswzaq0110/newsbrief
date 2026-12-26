"""生成評估：LLM 寫的句子有多少被查核器刪除？原因是什麼？

題目是 2021 年以後的新聞標題。同時輸出 CSV，讓你人工標註查核器判斷得對不對。
執行：python -m evaluation.eval_generate
"""
import csv
import json
from collections import Counter

import numpy as np

from evaluation.eval_retrieve import load_questions
from newsbrief.config import RESULTS, SEED, TEST_FROM
from newsbrief.generate import Writer, pick_evidence
from newsbrief.retrieve import Retriever
from newsbrief.verify import Verifier

N, BATCH = 60, 10


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("輸出目錄", RESULTS)
    r = Retriever()
    verifier = Verifier(r.embedder)
    questions = [q for q in load_questions(r.articles) if q[2] >= TEST_FROM]
    questions = [questions[i] for i in np.random.default_rng(SEED).permutation(len(questions))[:N]]

    jobs = []
    for src, title, day, _ in questions:
        evidence = pick_evidence(title, r.search(title, before=day, k=5, exclude=src), r.embedder)
        if evidence:
            jobs.append((title, evidence))
    jobs.sort(key=lambda j: sum(len(e.sentence) for e in j[1]))  # 長度相近的一起生成，比較快

    writer, rows, trust_llm, by_system, same = Writer(), [], Counter(), Counter(), []
    for s in range(0, len(jobs), BATCH):
        for (title, evidence), points in zip(jobs[s:s + BATCH], writer.write_many(jobs[s:s + BATCH])):
            # 做法一：相信 LLM 標的出處
            cited = [(c, evidence[e].text) for c, e in points if e is not None]
            trust_llm.update(v.reason.split("：")[0] or "通過" for v in verifier.check_many(cited))
            trust_llm["沒有標出處"] += len(points) - len(cited)
            # 做法二：系統回填出處（正式流程使用）
            found = verifier.attribute([c for c, _ in points], [e.text for e in evidence])
            for (claim, e), (j, v) in zip(points, found):
                rows.append([title, claim, evidence[j].text, "保留" if v.ok else "刪除", v.reason, ""])
                by_system[v.reason.split("：")[0] or "通過"] += 1
                if e is not None:
                    same.append(evidence[e].article_id == evidence[j].article_id)

    total = len(rows)
    report = {"線索數": len(jobs), "LLM 句數": total,
              "相信 LLM 標的出處": dict(trust_llm.most_common()),
              "系統回填出處": dict(by_system.most_common()),
              "通過比例": {"相信 LLM": round(trust_llm["通過"] / total, 4), "系統回填": round(by_system["通過"] / total, 4)},
              "LLM 標的報導和系統找的相同": round(float(np.mean(same)), 4)}
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (RESULTS / "generate.json").write_text(text, encoding="utf-8")
    with open(RESULTS / "claims_to_label.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["線索", "LLM 句子", "出處", "系統判斷", "原因", "人工判斷（對/錯）"])
        w.writerows(rows)
    print(text)


if __name__ == "__main__":
    main()
