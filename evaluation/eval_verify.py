"""查核器評估：能抓出多少種被動過手腳的句子？

正例：真實標題 + 該篇報導開頭（標題本來就是人寫的改寫句）。
負例：在標題動手腳，或配上別篇報導當出處。
執行：python -m evaluation.eval_verify
"""
import json
import random
import re

import numpy as np

from newsbrief.config import RESULTS, SEED, TEST_FROM
from newsbrief.retrieve import Embedder, load_articles
from newsbrief.verify import broken_rule, coverage

PLACES = "中國 美國 日本 台灣 香港 印度 俄羅斯 英國 法國 德國 韓國 泰國 以色列 烏克蘭 澳洲 加拿大 巴西 印尼 越南 埃及".split()
OPPOSITE = [("增加", "減少"), ("上升", "下降"), ("上漲", "下跌"), ("通過", "否決"), ("支持", "反對"), ("同意", "拒絕"),
            ("開始", "結束"), ("成功", "失敗"), ("承認", "否認"), ("逮捕", "釋放"), ("擊敗", "不敵"), ("恢復", "暫停"), ("批准", "駁回")]
FLIP = dict(OPPOSITE) | {b: a for a, b in OPPOSITE}


def lead(body, limit=300):
    """報導開頭，切在句尾。"""
    return re.match(rf"(?s).{{0,{limit}}}(?:[。！？\n]|$)|.{{0,{limit}}}", body).group(0)


def tamper_number(title, rng):
    hits = list(re.finditer(r"\d+", title))
    if not hits:
        return None
    m = rng.choice(hits)
    return title[:m.start()] + str(int(m.group()) + rng.randint(1, 9)) + title[m.end():]


def tamper_place(title, source, rng):
    here = [p for p in PLACES if p in title]
    others = [p for p in PLACES if p not in source and p not in title]
    return title.replace(rng.choice(here), rng.choice(others)) if here and others else None


def tamper_opposite(title, source):
    for word, flipped in FLIP.items():
        if word in title and flipped not in source:
            return title.replace(word, flipped)
    return None


def build(articles, vectors, rng):
    """回傳 [(類型, 句子, 出處)]"""
    out = []
    similar = vectors @ vectors.T
    np.fill_diagonal(similar, -1)
    leads = [lead(b) for b in articles["body"]]
    for i, title in enumerate(articles["title"]):
        out.append(("正確", title, leads[i]))
        out.append(("張冠李戴（最像的另一篇）", title, leads[int(similar[i].argmax())]))
        for kind, t in [("改數字", tamper_number(title, rng)), ("換地名", tamper_place(title, leads[i], rng)),
                        ("語意相反", tamper_opposite(title, leads[i]))]:
            if t:
                out.append((kind, t, leads[i]))
    return out


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("輸出目錄", RESULTS)
    rng = random.Random(SEED)
    a = load_articles()
    a = a[a["title"].str.len().between(8, 40)]
    is_test = a["date"] >= TEST_FROM
    embedder = Embedder()

    def features(frame):
        v = embedder.encode((frame["title"] + "\n" + frame["body"]).tolist())
        rows = build(frame, v, rng)
        c, s = embedder.encode([r[1] for r in rows]), embedder.encode([r[2] for r in rows])
        return (np.array([r[0] for r in rows]),
                np.array([bool(broken_rule(r[1], r[2])) for r in rows]),
                np.array([coverage(r[1], r[2]) for r in rows]), (c * s).sum(1), rows)

    dev = features(a[~is_test].sample(1500, random_state=SEED))
    test = features(a[is_test].sample(1500, random_state=SEED))

    def reject(f, min_cov, min_sim):
        return f[1] | (f[2] < min_cov) | (f[3] < min_sim)

    def summary(f, r):
        return {k: round(float(r[f[0] == k].mean()), 4) for k in dict.fromkeys(f[0])}

    # 漏放一句假的，比誤刪一句真的嚴重。條件：真句誤刪率不超過 15%，在這之下抓到越多越好。
    best, choice = -1, None
    for mc in np.arange(0, 0.8, 0.05):
        for ms in np.arange(0.3, 0.9, 0.025):
            s = summary(dev, reject(dev, mc, ms))
            caught = np.mean([v for k, v in s.items() if k != "正確"])
            if s["正確"] <= 0.15 and caught > best:
                best, choice = caught, (round(float(mc), 3), round(float(ms), 3))

    report = {"選出的門檻": {"MIN_COVERAGE": choice[0], "MIN_SIMILARITY": choice[1]},
              "說明": "數值是『被刪除的比例』。正確句越低越好，其他越高越好。",
              "test 句數": {k: int((test[0] == k).sum()) for k in dict.fromkeys(test[0])},
              "只用規則關卡": summary(test, test[1]),
              "三道關卡（dev）": summary(dev, reject(dev, *choice)),
              "三道關卡（test）": summary(test, reject(test, *choice))}
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (RESULTS / "verify.json").write_text(text, encoding="utf-8")
    print(text)
    wrong = [r for r, x, n in zip(test[4], reject(test, *choice), test[1]) if r[0] == "正確" and n]
    print("\n正確句卻被規則關卡刪掉的例子：")
    for _, t, s in wrong[:12]:
        print("-", t, "|", broken_rule(t, s), "|", s[:70].replace("\n", " "))


if __name__ == "__main__":
    main()
