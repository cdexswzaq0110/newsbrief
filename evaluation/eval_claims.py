"""查證系統的成績單。分五段量，才知道錯在哪裡。

judge   判斷力：直接給它正確的原文，會不會判？也和「只看主張」「比對字面」這些笨方法比較。
search  找原文：AI 題庫的正確段落，有沒有排進前 K 段？
desk    端到端：只給一句主張，從找原文到下結論全部自己來。這才是記者實際遇到的狀況。
outside 越界：問公告從來沒談過的事，只有「證據不足」是對的。不需要標答案，所以能出很多題。
headlines 真實標題：可靠媒體寫的新聞，官方公告幾乎不可能和它相反。說成矛盾，就是冤枉。也不需要標答案。

最重要的數字是「錯誤支持率」：不該支持的題目裡，有多少被說成支持。越低越好。

執行：python -m newsbrief.sources                   先收公告
     python -m evaluation.eval_claims judge
     python -m evaluation.eval_claims search
     python -m evaluation.eval_claims desk          開發組，可以看錯題、改規則
     python -m evaluation.eval_claims desk --held   保留組。第一次的成績在 results/claims/first-exam
     python -m evaluation.eval_claims desk --fresh  新考卷，模型和規則都定案後只考一次
     python -m evaluation.eval_claims outside [--held]
     python -m evaluation.eval_claims headlines [--held]   先執行 python -m evaluation.headlines 收標題
加上 --wide：把另外收到的公告也放進來，看範圍變大時還找不找得到。新考卷固定用這個範圍
加上 --torch 訓練輸出的資料夾 --temperature 1.3：比較其他版本的模型
"""
import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
from scipy.stats import beta

from newsbrief import judge as judging
from newsbrief.check import FactDesk
from newsbrief.claims import extract
from newsbrief.config import CLAIM_MODEL, ROOT, RUNTIME, SEED
from newsbrief.evidence import EvidenceIndex, MultilingualEmbedder
from newsbrief.facts import digits
from newsbrief.judge import REFUTED, SUPPORTED, UNKNOWN, VERDICTS, ClaimModel, Judge, Judgement
from newsbrief.ledger import Ledger
from newsbrief.retrieve import top_k
from newsbrief.sources import WATCH
from .claim_data import cfever, given_evidence, grams, outside, unrelated, vitaminc_cross, xnli_cross

QUESTIONS, HEADLINES = ROOT / "evaluation/ai_claims.json", ROOT / "data/headlines.json"
TODAY = date(2026, 12, 26)                       # 題庫的截止日，之後發布的公告一律看不到
SPLITS = dict(dev="開發組", held="保留組", fresh="新考卷")
NO_SECOND = dict(same_matter=lambda text, passage: True)       # 關掉第二意見，看它到底有沒有用


class TorchModel:
    """還沒轉成 ONNX 的模型，用來比較不同訓練資料的效果。"""

    def __init__(self, folder, temperature):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.tok = torch, AutoTokenizer.from_pretrained(folder)
        self.model = AutoModelForSequenceClassification.from_pretrained(folder, dtype=torch.float32).eval()
        self.model.to("cuda" if torch.cuda.is_available() else "cpu")
        label = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.order = [label[k] for k in ("entailment", "neutral", "contradiction")]
        self.settings = dict(temperature=temperature, support_at=.7, refute_at=.4, version=Path(folder).name)

    def __call__(self, pairs, batch=32):
        out = np.zeros((len(pairs), 3), np.float32)
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = self.tok([pairs[i][0] for i in idx], [pairs[i][1] for i in idx], truncation="only_first", max_length=320,
                           padding=True, return_tensors="pt").to(self.model.device)
            with self.torch.inference_mode():
                logits = self.model(**enc).logits.float()[:, self.order] / self.settings["temperature"]
            out[idx] = logits.softmax(1).cpu().numpy()
        return out


class Remember:
    """同一個模型、同一對文字只算一次。改規則或門檻時，不用整份重跑。"""

    def __init__(self, model):
        self.model, self.settings, self.second = model, model.settings, getattr(model, "second", None)
        self.path = RUNTIME / "evaluations" / f"pairs-{model.settings['version']}-{model.settings['temperature']}.json"
        self.known = json.loads(self.path.read_text(encoding="utf8")) if self.path.exists() else {}

    def __call__(self, pairs):
        keys = [hashlib.sha256("\0".join(p).encode()).hexdigest()[:20] for p in pairs]
        new = {k: p for k, p in zip(keys, pairs) if k not in self.known}
        if new:
            self.known |= {k: [round(float(x), 5) for x in row] for k, row in zip(new, self.model(list(new.values())))}
        return np.array([self.known[k] for k in keys], np.float32)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.known), encoding="utf8")


def measure(truth, guess):
    """truth 與 guess 都是 0 支持、1 證據不足、2 矛盾。"""
    truth, guess = np.asarray(truth), np.asarray(guess)
    f1 = [2 * ((guess == k) & (truth == k)).sum() / max((guess == k).sum() + (truth == k).sum(), 1) for k in range(3)]
    rate = lambda hit, base: round(float((hit & base).sum() / max(base.sum(), 1)), 4)
    return dict(題數=len(truth), 正確率=round(float((truth == guess).mean()), 4), MacroF1=round(float(np.mean(f1)), 4),
                錯誤支持率=rate(guess == 0, truth != 0), 說支持時答對=rate(truth == 0, guess == 0),
                支持找回=rate(guess == 0, truth == 0), 矛盾找回=rate(guess == 2, truth == 2), 不足找回=rate(guess == 1, truth == 1),
                有給答案=round(float((guess != 1).mean()), 4),
                對照表=[[int(((truth == a) & (guess == b)).sum()) for b in range(3)] for a in range(3)])


def decide(scores, settings):
    """把三個機率變成答案：支持要過比較高的門檻，兩邊都沒把握就是證據不足。"""
    yes, no = scores[:, 0], scores[:, 2]
    return np.where(yes >= settings["support_at"], 0, np.where((no >= settings["refute_at"]) & (no > yes), 2, 1))


def interval(groups, truth, guess, times=2000):
    """95% 信賴區間。同一份公告的題目彼此相關，所以整份公告一起抽。"""
    rng, groups, truth, guess = np.random.default_rng(SEED), np.array(groups), np.array(truth), np.array(guess)
    where, rows = [np.flatnonzero(groups == g) for g in dict.fromkeys(groups)], []
    for _ in range(times):
        i = np.concatenate([where[k] for k in rng.integers(len(where), size=len(where))])
        m = measure(truth[i], guess[i])
        rows.append((m["MacroF1"], m["錯誤支持率"]))
    low, high = np.percentile(rows, [2.5, 97.5], axis=0)
    # 一次都沒錯時，重抽永遠得到 0。所以另外算「就算運氣很好，真正的錯誤率最高可能是多少」
    wrong, asked = int(((guess == 0) & (truth != 0)).sum()), int((truth != 0).sum())
    return dict(MacroF1=[round(float(low[0]), 4), round(float(high[0]), 4)], 錯誤支持率=[round(float(low[1]), 4), round(float(high[1]), 4)],
                錯誤支持率上限=round(float(beta.ppf(.95, wrong + 1, asked - wrong)), 4), 錯誤支持題數=[wrong, asked])


def simple_methods():
    """三個不用語言模型的笨方法。輸給它們，就代表模型沒有存在的必要。"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    train, tune, test = cfever("train"), cfever("tune"), cfever("test")
    label = lambda rows: np.array([r["label"] for r in rows])
    claims = lambda rows: [r["claim"] for r in rows]
    only = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=3, sublinear_tf=True),
                         LogisticRegression(C=2, max_iter=300, class_weight="balanced")).fit(claims(train), label(train))
    share = lambda rows: np.array([len(grams(r["claim"]) & grams("".join(given_evidence(r)))) / max(len(grams(r["claim"])), 1) for r in rows])
    s = share(tune)
    cut = max(np.linspace(0, 1, 41), key=lambda t: ((s >= t) == (label(tune) == 0)).mean())
    return {"全部猜支持": measure(label(test), np.zeros(len(test), int)),
            "只看主張，不看原文": measure(label(test), only.predict(claims(test))),
            "字面重疊夠多就算支持": measure(label(test), np.where(share(test) >= cut, 0, 1))}


def run_judge(model):
    sets = {"CFEVER 測試（中文原文）": [("".join(given_evidence(r)), r["claim"], r["label"]) for r in cfever("test")],
            "XNLI（英文原文、中文主張）": [(r["evidence"], r["claim"], r["label"]) for r in xnli_cross("test", 1000)],
            "VitaminC（英文原文只差一點）": [(r["evidence"], r["claim"], r["label"]) for r in vitaminc_cross("test")],
            "不相干的英文原文": [x for rows in (xnli_cross("test", 1000), vitaminc_cross("test")) for x in unrelated(rows, 300, random.Random(SEED))]}
    out = dict(模型=model.settings)
    for name, rows in sets.items():
        truth = np.array([y for *_, y in rows])
        p = model([(e, c) for e, c, _ in rows])
        out[name] = dict(直接選最高的=measure(truth, p.argmax(1)),
                         加上門檻=measure(truth, decide(p, model.settings)))
        if name.startswith("CFEVER"):
            curve = []
            for t in np.arange(.34, .97, .03):
                said = p[:, 0] >= t
                curve.append([round(float(t), 2), round(float((said & (truth == 0)).sum() / (truth == 0).sum()), 4),
                              round(float((said & (truth != 0)).sum() / (truth != 0).sum()), 4)])
            out["支持門檻曲線"] = dict(欄位=["門檻", "支持找回", "錯誤支持率"], 數值=curve)
    return out


def questions(split):
    data = json.loads(QUESTIONS.read_text(encoding="utf8"))["公告"]
    return [dict(url=a["url"], topic=a["稿件標題"], label=VERDICTS.index(label), claim=claim, quote=quote[0] if quote else "")
            for a in data if a["split"] == split for label, claim, *quote in a["題目"]]


def build_index(rows, wide=False):
    """題目的標籤是對照 WATCH 這批公告標的，所以主要成績只用這批。wide 會再加入其他公告。"""
    documents, page = Ledger().documents(TODAY), lambda d: d["url"].split("#")[0]
    if lost := {r["url"] for r in rows} - {page(d) for d in documents}:
        raise SystemExit("紀錄本裡沒有這些公告，請先執行 python -m newsbrief.sources：\n" + "\n".join(sorted(lost)))
    return EvidenceIndex([d for d in documents if wide or page(d) in WATCH], MultilingualEmbedder())


def plain(text):
    return "".join(c for c in text.lower() if c.isalnum())


def run_search(split, wide):
    rows = [r for r in questions(split) if r["quote"] and r["label"] != 1]      # 證據不足的題目沒有正確段落可找
    index = build_index(rows, wide)
    texts, ks = [plain(p.text) for p in index.passages], (1, 3, 5, 10, 20)
    allowed = np.flatnonzero((index.days <= np.datetime64(TODAY)) & (index.kinds == "official"))
    vectors = index.embedder.encode([r["claim"] for r in rows], "query: ")

    def formal(r):
        [claim], _ = extract(r["claim"], r["topic"])
        return index.search(claim.text, TODAY, 20, r["topic"], about=claim.about)
    ways = {
        "只比字面（BM25）": lambda r, q: allowed[top_k(index.bm25_text.scores(digits(r["claim"]))[allowed], 20)],
        "只比語意（多語向量）": lambda r, q: allowed[top_k((index.v_text @ q)[allowed], 20)],
        "字面＋語意（RRF）": lambda r, q: allowed[top_k(index._mix(index.bm25_text.scores(digits(r["claim"]))[allowed], (index.v_text @ q)[allowed]), 20)],
        "正式：先挑公告，再找段落": lambda r, q: [next(i for i, x in enumerate(index.passages) if x is p) for p, _ in formal(r)]}
    out = dict(題數=len(rows), 收錄公告=len(set(index.owner)), 段落數=len(index.passages))
    for name, find in ways.items():
        place = []
        for r, q in zip(rows, vectors):
            hit = [i for i, k in enumerate(find(r, q)) if plain(r["quote"]) in texts[k]]
            place.append(hit[0] + 1 if hit else 99)
        out[name] = {f"Recall@{k}": round(float(np.mean(np.array(place) <= k)), 4) for k in ks}
    return out


def answer(rows, index, model, k=None, rules=True, parts=True, about=True, **settings):
    """跑完整流程，回傳每題的判定。從拆主張開始，設定也讀正式程式的，考的才是記者真正在用的東西。
    後面幾個參數用來關掉某個步驟，看它到底有沒有用。settings 會暫時換掉 Judge 的設定，例如 FADE=0。"""
    checks = judging.missing_names, judging.missing_numbers
    if not rules:
        judging.missing_names = judging.missing_numbers = lambda *_: []
    try:
        judge = Judge(model, index.embedder)
        vars(judge).update(settings)
        out = []
        for r in rows:
            claims, skipped = extract(r["claim"], r["topic"])
            if skipped:                          # 查證台不會去查這一句，等於沒有回答
                out.append(Judgement(UNKNOWN, 0.0, 0.0, "沒有查：" + skipped[0].reason))
                continue
            [claim] = claims
            hits = index.search(claim.text, TODAY, k or FactDesk.CANDIDATES, r["topic"], about=claim.about if about else ())
            out.append(judge(claim if parts else replace(claim, parts=()), hits))
        return out
    finally:
        judging.missing_names, judging.missing_numbers = checks


def run_desk(model, split, wide):
    rows = questions(split)
    index, truth, groups = build_index(rows, wide), [r["label"] for r in rows], [r["url"] for r in rows]
    start = time.perf_counter()
    results = answer(rows, index, model)
    seconds = time.perf_counter() - start
    code = lambda xs: [VERDICTS.index(x.verdict) for x in xs]
    # 判對了還不夠，拿給記者看的那一段也要對。只算有指定原文、而且判對的題目
    shown = [[plain(r["quote"]) in plain(p.text) for p in (x.passage, *x.more)] for r, x in zip(rows, results)
             if r["quote"] and r["label"] != 1 and VERDICTS[r["label"]] == x.verdict]
    out = dict(模型=model.settings, 題組=SPLITS[split], 出題公告=len(set(groups)),
               收錄公告=len(set(index.owner)), 段落數=len(index.passages), 秒=round(seconds, 1),
               正式=measure(truth, code(results)), 信賴區間=interval(groups, truth, code(results)),
               引用=dict(題數=len(shown), 第一段就是指定原文=round(float(np.mean([s[0] for s in shown])), 4),
                       三段內有指定原文=round(float(np.mean([any(s) for s in shown])), 4)))
    if split == "dev" and not wide:                         # 其他題組只看最後成績，不拿來比較設定
        variants = {"拿掉數字與主角規則": dict(rules=False), "不看相關程度": dict(FADE=0), "不看時間遠近": dict(HALF_LIFE=1e9),
                    "相關與時間都不看": dict(FADE=0, HALF_LIFE=1e9), "不拆分句": dict(parts=False), "不管前文在說誰": dict(about=False), "不問第二意見": NO_SECOND,
                    "只精讀 5 段": dict(k=5), "精讀 20 段": dict(k=20)}
        out["拿掉一個步驟"] = {name: measure(truth, code(answer(rows, index, model, **v))) for name, v in variants.items()}
    detail = [dict(正解=VERDICTS[r["label"]], 判定=x.verdict, 主張=r["claim"], 理由=x.reason, 支持=round(x.support, 3), 矛盾=round(x.refute, 3),
                   原文=x.passage.text if x.passage else "", 網址=r["url"]) for r, x in zip(rows, results)]
    folder = RUNTIME / "evaluations"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"desk-{split}{'-wide' if wide and split != 'fresh' else ''}-{model.settings['version']}.json").write_text(json.dumps(detail, ensure_ascii=False, indent=1), encoding="utf8")
    if split == "dev":
        print(*(f"✕ 正解{d['正解']}，判{d['判定']}｜{d['主張']}｜{d['理由']}" for d in detail if d["正解"] != d["判定"]), sep="\n")
    return out


def run_outside(model, split):
    """問公告從來沒談過的事。擋這種錯的兩條規則，各拿掉一次再考，才知道有沒有用。"""
    own = [r for s in ("dev", "held", "fresh") if (s == "dev") == (split == "dev") for r in questions(s)]
    groups, index = outside(split, own), build_index([], wide=True)
    out = dict(模型=model.settings, 題組=SPLITS[split], 收錄公告=len(set(index.owner)))
    for name, change in (("正式", {}), ("拿掉看不出在說誰的規則", dict(RELATED=0)), ("不問第二意見", NO_SECOND)):
        out[name] = {}
        for group, texts in groups.items():
            results = answer([dict(claim=t, topic="") for t in texts], index, model, **change)
            said = [x.verdict for x in results]
            out[name][group] = dict(題數=len(said), 說成支持=said.count("支持"), 說成矛盾=said.count("矛盾"),
                                    沒有查=sum(x.reason.startswith("沒有查") for x in results))
    return out


def run_headlines(model, split):
    """真實新聞標題走完整條路。一則標題常有兩三句，每句都查；只要一句被說成矛盾，就算冤枉了這則標題。"""
    titles, index = json.loads(HEADLINES.read_text(encoding="utf8"))[split], build_index([], wide=True)
    out = dict(模型=model.settings, 題組=SPLITS[split], 標題=len(titles), 日期=[min(t["day"] for t in titles), max(t["day"] for t in titles)])
    detail = []
    for name, change in (("正式", {}), ("不問第二意見", NO_SECOND)):
        judge, said = Judge(model, index.embedder), []
        vars(judge).update(change)
        for t in titles:
            results = [(c.text, judge(c, index.search(c.text, TODAY, FactDesk.CANDIDATES, about=c.about))) for c in extract(t["title"])[0]]
            said.append([x.verdict for _, x in results])
            detail += [dict(設定=name, 標題=t["title"], 主張=text, 判定=x.verdict, 原文=x.passage.text if x.passage else "") for text, x in results if x.verdict != UNKNOWN]
        every = [v for row in said for v in row]
        out[name] = dict(查了幾句=len(every), 說成支持=every.count(SUPPORTED), 說成矛盾=every.count(REFUTED), 被冤枉的標題=sum(REFUTED in row for row in said))
    (RUNTIME / "evaluations").mkdir(parents=True, exist_ok=True)
    (RUNTIME / f"evaluations/headlines-{split}-{model.settings['version']}.json").write_text(json.dumps(detail, ensure_ascii=False, indent=1), encoding="utf8")
    return out


def compare(new, old):
    """挑戰者不能比現任差：錯誤支持率不能變高，正確率最多少 3 個百分點（開發組大約兩題，屬於正常的跳動）。"""
    a, b = new["正式"], old["正式"]
    print(f"和現任版本比：正確率 {b['正確率']:.1%} → {a['正確率']:.1%}，錯誤支持率 {b['錯誤支持率']:.1%} → {a['錯誤支持率']:.1%}")
    if a["錯誤支持率"] > b["錯誤支持率"] or a["正確率"] < b["正確率"] - .03:
        raise SystemExit("比現任版本差，先停在這裡。請看錯題，再決定要改進還是放棄這一版。")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", choices=["judge", "simple", "search", "desk", "outside", "headlines"])
    group = p.add_mutually_exclusive_group()
    group.add_argument("--held", dest="split", action="store_const", const="held", default="dev", help="用保留組")
    group.add_argument("--fresh", dest="split", action="store_const", const="fresh", help="用新考卷，只考一次")
    p.add_argument("--wide", action="store_true", help="在更多公告裡找")
    p.add_argument("--torch", type=Path, help="改用還沒轉檔的模型")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--threads", type=int, help="最多用幾個 CPU 執行緒")
    p.add_argument("--out", type=Path, default=ROOT / "results/claims", help="成績單放哪裡。候選模型要放在別的資料夾，才不會蓋掉正式成績")
    p.add_argument("--than", type=Path, help="現任版本的成績單。比它差就用失敗結束，管線不會往下走")
    args = p.parse_args()
    split, wide = args.split, args.wide or args.split == "fresh"
    if args.part in ("judge", "desk", "outside", "headlines"):
        model = Remember(TorchModel(args.torch, args.temperature) if args.torch else ClaimModel(CLAIM_MODEL, args.threads))
        report = (run_judge(model) if args.part == "judge" else run_desk(model, split, wide) if args.part == "desk"
                  else run_outside(model, split) if args.part == "outside" else run_headlines(model, split))
        model.save()
    else:
        report = simple_methods() if args.part == "simple" else run_search(split, wide)
    name = args.part + (f"-{split}" if args.part in ("search", "desk", "outside", "headlines") else "") + "-wide" * (args.wide and split != "fresh") + (f"-{args.torch.name}" if args.torch else "")
    path = args.out / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf8")
    print(json.dumps(report, ensure_ascii=False)[:3000])
    if args.than:
        compare(report, json.loads(args.than.read_text(encoding="utf8")))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
