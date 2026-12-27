"""親自標一次 12 月 AI 題庫，再算出和 AI 初標的一致程度。

為什麼一定要做：題目和標籤都是 AI 寫的。出題的人改自己的考卷，成績不能全信。
標註時看不到 AI 的答案，全部標完才比較。Cohen's kappa 會扣掉「剛好猜中」的部分，
0.8 以上可以放心使用，0.6 到 0.8 要回頭看分歧的題目，0.6 以下代表標註規則沒寫清楚。

開始標：python -m evaluation.label_claims --name 你的名字      （按 q 離開，下次會接著標）
看結果：python -m evaluation.label_claims --name 你的名字 --report
"""
import argparse
import json
import random
import sys
from collections import Counter

from newsbrief.config import ROOT, SEED

QUESTIONS = ROOT / "evaluation/ai_claims.json"
ANSWER = {"1": "支持", "2": "矛盾", "3": "證據不足"}


def questions():
    """回傳 [(題號, 公告, 主張, AI 初標)]。題號由主張內容決定，題庫增減時舊標註不會對錯題。"""
    data = json.loads(QUESTIONS.read_text(encoding="utf8"))
    return [(f"{row['url']}|{claim}", row, claim, label) for row in data["公告"] for label, claim, *_ in row["題目"]]


def kappa(pairs):
    """pairs 是 [(甲的答案, 乙的答案)]。1 是完全一致，0 是和亂猜差不多。"""
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(first[k] * second[k] for k in first) / n ** 2      # 兩個人各標各的，剛好相同的機率
    return 1.0 if chance == 1 else (observed - chance) / (1 - chance)


def label(path):
    done = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    todo = [q for q in questions() if q[0] not in done]
    random.Random(SEED).shuffle(todo)                    # 打散順序，才不會從前後題猜出答案
    print(f"已標 {len(done)} 題，還有 {len(todo)} 題。請打開公告原文找答案，不要憑印象。\n"
          "1 支持：原文明確說了同一件事\n2 矛盾：原文說的相反，或有一部分相反\n3 證據不足：原文沒提到，不代表是假的")
    for i, (key, row, claim, _) in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {claim}\n原文：{row['url']}")
        while (answer := input("1 支持／2 矛盾／3 證據不足／q 離開：").strip().lower()) not in {*ANSWER, "q"}:
            print("請輸入 1、2、3 或 q")
        if answer == "q":
            break
        done[key] = ANSWER[answer]
        path.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf8")     # 每題都存，中斷不會白做


def report(path):
    done = json.loads(path.read_text(encoding="utf8"))
    rows = [(done[key], ai, claim, row["url"]) for key, row, claim, ai in questions() if key in done]
    if not rows:
        raise SystemExit("還沒有標註，先執行不加 --report 的指令")
    pairs = [(human, ai) for human, ai, *_ in rows]
    print(f"標了 {len(rows)} 題，一致 {sum(a == b for a, b in pairs) / len(rows):.1%}，Cohen's kappa {kappa(pairs):.3f}")
    for human, ai, claim, url in rows:
        if human != ai:
            print(f"\n你標「{human}」，AI 標「{ai}」：{claim}\n{url}")
    print("\n分歧的題目請重看原文。確定是 AI 標錯，就改 evaluation/ai_claims.json，再重跑 python -m evaluation.eval_claims")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="標註者代號，兩個人標就用兩個名字")
    p.add_argument("--report", action="store_true", help="只看一致程度")
    args = p.parse_args()
    target = ROOT / "data" / f"labels-{args.name}.json"
    (report if args.report else label)(target)
