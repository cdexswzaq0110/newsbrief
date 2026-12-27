"""訓練「第二意見」：主模型要說「矛盾」時，再確認原文和主張是不是真的在談同一件事。

為什麼需要：公開題庫預設兩段話在講同一件事。所以公告根本沒提的消息，例如「OpenAI 執行長辭職」，主模型常說「和原文相反」。
拿 75 則真實的新聞標題來測，有 9 則被冤枉。

先試過這些，都是一邊變好、另一邊變差，所以沒有採用（數字都在 results/claims/second-opinion.json）：
- 補教材重練主模型：隨口問的句子不再亂說矛盾，卻連真的矛盾也不敢說了。把新舊模型平均、調整題目比例、只重練最後一層，都一樣。
- 把矛盾的門檻從 .4 提高到 .7：標題的誤報一樣剩 3 則，但 27 題真矛盾從抓到 26 題掉到 19 題。

最後主模型不動，另外訓練一個只有 386 個數字的小模型，專看主模型喊「矛盾」的題目，學會分辨真矛盾和誤報。
答案由出題方式決定，不需要人工標註：
- 真矛盾：把公告的一句話翻成中文，再改一個數字或換一個反義詞。另外加上三份公開題庫的矛盾題。
- 誤報：把句子的主角換成別家；或把真人寫的維基主張換成公司名，配上我們自己搜尋到的段落。公告不可能談過這些事。

一個差點沒發現的陷阱：起初真矛盾只用公開題庫，誤報全部來自公告。練習時滿分，上場卻一題真矛盾都不剩，
因為它只學會「看到公告就說是誤報」。兩種答案都要有公告，它才會真的去比內容。門檻也要用公告的題目來訂。

定案後考封存的題目，要老實說：75 則真實標題，被冤枉的從 16 則降到 10 則，代價是 52 題真矛盾少抓 4 題（都變成證據不足）。
可是只把門檻調到 .6 也差不多（9 則、少抓 6 題）。開發組上的大勝沒有重現，因為做法就是看著開發組選的。
所以還不能說它比調門檻好。下一版換新考卷時兩種一起考，平手就拿掉它，少維護一個模型。

執行：python -m evaluation.second_opinion lessons                         出題，寫到 data/own。要先開 Ollama 翻譯模型
     python -m evaluation.second_opinion train 主模型資料夾 --out 資料夾    訓練，RTX 3060 約 5 分鐘，寫出 second.json
"""
import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from newsbrief.claims import NAME
from newsbrief.config import SEED
from newsbrief.evidence import EvidenceIndex, MultilingualEmbedder, sentences
from newsbrief.ledger import Ledger
from .claim_data import DATA, cfever, vitaminc_cross, xnli_cross
from .eval_claims import QUESTIONS, TODAY, TorchModel, decide

FOLDER = DATA / "own"
KEEP = 99                 # 門檻要留住百分之幾的真矛盾。漏掉真矛盾比多一次誤報嚴重，所以訂得很高
STRENGTH = 0.01           # 邏輯迴歸的 C，越小越不容易死背
FIRMS = re.compile(r"Google DeepMind|OpenAI|Google|Anthropic|ChatGPT|Gemini|Claude|我們")
OTHERS = "聯合報 中央社 三星 索尼 小米 騰訊 特斯拉 亞馬遜 鴻海 聯發科 教育部 台北市政府 微軟 蘋果 輝達 Meta 百度 甲骨文".split()
NAMES = "OpenAI Google Anthropic 微軟 輝達 蘋果 Meta 國科會 數發部 台積電 ChatGPT Claude Gemini".split() + ["Google DeepMind"]
OPPOSITE = [("不會", "會"), ("不能", "可以"), ("無法", "可以"), ("沒有", "已經有"), ("不是", "是"), ("不支援", "支援"), ("可以", "不能"), ("能夠", "無法"),
            ("允許", "禁止"), ("增加", "減少"), ("提高", "降低"), ("提升", "降低"), ("減少", "增加"), ("降低", "提高"), ("更快", "更慢"), ("更高", "更低"),
            ("更多", "更少"), ("更好", "更差"), ("所有", "只有少數"), ("開始", "停止"), ("支援", "不支援"), ("首次", "第二次"), ("首個", "最後一個"),
            ("之前", "之後"), ("有助於", "無助於"), ("需要", "不需要"), ("仍", "不再"), ("最先進", "最落後"), ("最高", "最低"), ("超過", "不到"),
            ("成功", "失敗"), ("公開", "不公開"), ("免費", "要付費"), ("會", "不會"), ("能", "不能")]


def opposite(text, rng):
    """把一句話改成相反的意思：有數字就改數字，沒有才換反義詞。改不了就回傳空字串。"""
    found = list(re.finditer(r"(?<![A-Za-z\d.\-‑])(?<![A-Za-z] )\d[\d,]*(?:\.\d+)?(?![\d.]*[A-Za-z\-])", text))      # 型號裡的數字不改
    if found:
        m = rng.choice(found)
        value, after = float(m[0].replace(",", "")), text[m.end():].lstrip()[:1]
        year = 1900 <= value <= 2100 and "," not in m[0]
        new = (value % 12 + 1 if after == "月" else (value + 9) % 28 + 1 if after == "日" else value + rng.choice((-2, -1, 1, 2)) if year
               else value * rng.choice((2, 3, .5)) if value >= 2 else value + rng.choice((2, 3)))
        new = f"{new:,.0f}" if "," in m[0] else f"{new:g}" if value < 1000 and not year else f"{new:.0f}"
        return text[:m.start()] + new + text[m.end():] if new != m[0] else ""
    for old, new in OPPOSITE:                               # 「機會」「可能」這類詞裡面的會和能，不能換
        at = [m.start() for m in re.finditer(old, text)
              if not re.search(r"[機社協學委大不員可功性效也還而但只就都於總凡或若]$", text[:m.start()]) and text[m.end():m.end() + 1] not in tuple("議員計力源夠否")]
        if len(at) == 1:                                    # 出現兩次以上，只改一個常常還是說得通
            return text[:at[0]] + new + text[at[0] + len(old):]
    return ""


def someone_else(text, rng):
    """把主角換成別家。原文說的是 OpenAI，既不能支持、也不能反駁微軟。"""
    return FIRMS.sub(rng.choice(OTHERS), text) if len(set(FIRMS.findall(text))) == 1 else ""


def spoken(passages, count, rng):
    """挑公告的句子翻成中文，回傳 [(段落, 中文)]。翻過的存起來，中斷後再執行會接著做。"""
    from .translate_vitaminc import translate
    picked, seen = [], set()
    for p in rng.sample(passages, len(passages)):
        good = [s for s in sentences(p.text) if 40 <= len(s) <= 220 and s[-1] in ".!" and s not in seen
                and not re.match(r"[a-z“\"(\[…]|(?:This|That|These|Those|It|They|He|She|We|You|I|Our|Their|And|But|So)\b", s)]     # 開頭是代名詞，單獨看不知道在說誰
        if good and len(picked) < count:
            picked.append((p, rng.choice(good)))
            seen.add(picked[-1][1])
    path = FOLDER / "spoken.json"
    known = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    todo = [s for _, s in picked if s not in known]
    with ThreadPoolExecutor(2) as pool:
        for i, (s, text) in enumerate(zip(todo, pool.map(translate, todo)), 1):
            known[s] = text
            if i % 100 == 0 or i == len(todo):
                path.write_text(json.dumps(known, ensure_ascii=False), encoding="utf8")
                print(f"翻譯 {i}/{len(todo)}", flush=True)
    out = [(p, known[s].strip().split("\n")[0]) for p, s in picked]
    return [(p, text) for p, text in out if 12 <= len(text) <= 110 and len(re.findall(r"[\u4e00-\u9fff]", text)) >= 8]


def unheard(count, rng):
    """公告沒談過的事：真人寫的維基主張，把主角換成公司名。"""
    out = []
    for r in rng.sample(cfever("train"), len(cfever("train"))):
        title = next(iter(r["page"].values()), "") if r["gold"] else ""
        if len(out) < count and len(title) >= 2 and title in r["claim"] and len(r["claim"]) <= 60 and not NAME.search(r["claim"]):
            out.append(r["claim"].replace(title, rng.choice(NAMES)))
    return out


def lessons():
    """出題一次就存檔。公告每小時都在變，不存下來，下次訓練出來的東西就不一樣。"""
    FOLDER.mkdir(parents=True, exist_ok=True)
    rng, book = random.Random(SEED), Ledger()
    exam = {a["url"].split("#")[0] for a in json.loads(QUESTIONS.read_text(encoding="utf8"))["公告"]}       # 出過考卷的公告不能用
    index = EvidenceIndex([d for d in book.documents(TODAY) if d["kind"] == "official" and d["url"].split("#")[0] not in exam], MultilingualEmbedder(ledger=book))
    rows = []
    for passage, text in spoken(index.passages, 1600, rng):
        rows += [dict(kind=kind, claim=claim, evidence=[passage.context]) for kind, claim in (("改成相反", opposite(text, rng)), ("換主角", someone_else(text, rng))) if claim]
    for claim in unheard(4000, rng):
        rows.append(dict(kind="沒談過的事", claim=claim, evidence=[p.context for p, _ in index.search(claim, TODAY, 10)]))
    (FOLDER / "lessons.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf8")
    print({kind: sum(r["kind"] == kind for r in rows) for kind in ("改成相反", "換主角", "沒談過的事")})


def shouted(model, rows):
    """留下主模型會喊「矛盾」的題目。一題配很多段時，只留它最想喊的那一段，和上線時一樣。"""
    pairs = [(e, r["claim"]) for r in rows for e in r["evidence"]]
    scores, out, at = model(pairs), [], 0
    for r in rows:
        mine = scores[at:at + len(r["evidence"])]
        best, at = int(mine[:, 2].argmax()), at + len(r["evidence"])
        if decide(mine[best:best + 1], model.settings)[0] == 2:
            out.append((r["evidence"][best], r["claim"]))
    return out


def train(folder, out):
    from .train_claims import cfever_examples         # 真的要訓練才載入 PyTorch。自動測試的環境沒有裝它
    model, embedder = TorchModel(folder, 1.25), MultilingualEmbedder()            # 溫度和正式版差不多就好，這裡只用來挑題目
    own, rng = [json.loads(line) for line in (FOLDER / "lessons.jsonl").open(encoding="utf8")], random.Random(SEED)
    public = [(r["evidence"], r["claim"]) for r in xnli_cross("train", 60000)[30000:42000] if r["label"] == 2]           # 主模型沒練過的那一半
    public += [(e, c) for e, c, label in rng.sample(cfever_examples(rng), 9000) if label == 2]
    public += [(r["evidence"], r["claim"]) for r in vitaminc_cross("train") if r["label"] == 2]
    official = shouted(model, [r for r in own if r["kind"] == "改成相反"])
    real = official + shouted(model, [dict(evidence=[e], claim=c) for e, c in public])
    false = shouted(model, [r for r in own if r["kind"] != "改成相反"])
    rows, label = real + false, np.array([1] * len(real) + [0] * len(false))
    a, b = embedder.encode([c for _, c in rows], "query: "), embedder.encode([e for e, _ in rows])
    x = np.hstack([a * b, (a * b).sum(1, keepdims=True)])                         # 和 newsbrief/judge.py 的 SecondOpinion 用同一種算法
    scale = StandardScaler().fit(x)
    learner = LogisticRegression(C=STRENGTH, max_iter=2000, class_weight="balanced")
    # 交叉驗證：每一題都由沒看過它的模型打分數。同一段原文的題目放在同一份，不然等於看過答案
    practice = cross_val_predict(learner, scale.transform(x), label, cv=GroupKFold(5), groups=[e for e, _ in rows], method="decision_function")
    at = float(np.percentile(practice[:len(official)], 100 - KEEP))               # 上線時讀的全是公告，所以只看公告的真矛盾
    learner.fit(scale.transform(x), label)
    weight = learner.coef_[0] / scale.scale_                                      # 把標準化併進權重，上線時就不用再算一次
    report = dict(真矛盾=len(real), 其中來自公告=len(official), 誤報=len(false), 要留住的真矛盾=KEEP / 100,
                  練習時擋掉的誤報=round(float((practice[len(real):] < at).mean()), 4), 練習時留住的全部真矛盾=round(float((practice[:len(real)] >= at).mean()), 4))
    out.mkdir(parents=True, exist_ok=True)
    (out / "second.json").write_text(json.dumps(dict(weight=[float(f"{w:.6g}") for w in weight], bias=float(learner.intercept_[0] - scale.mean_ @ weight), at=at, practice=report),
                                                ensure_ascii=False), encoding="utf8")
    print(report)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", choices=["lessons", "train"])
    p.add_argument("folder", type=Path, nargs="?", help="主模型的資料夾（還沒轉檔的那一份）")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    lessons() if args.part == "lessons" else train(args.folder, args.out)
