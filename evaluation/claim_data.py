"""查證模型的題目：主張、證據、人工標籤。原始資料放在 data/，不提交。

標籤固定為 0 支持、1 證據不足、2 矛盾。三種來源各補一種能力：
- CFEVER：繁中主張配中文維基句，成大團隊人工標註，是主要成績的依據。
- XNLI：同一題有英文和中文，拿英文前提配中文假設，練習跨語言。
- VitaminC：同一個主張配兩份只差一點的英文證據，專練「差一個數字就相反」。主張由本機翻譯模型譯成繁中。

執行：python -m evaluation.claim_data   （第一次約 20 秒，結果快取在 data/cfever/pairs-*.jsonl）
"""
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial

from newsbrief.config import ROOT, SEED

DATA = ROOT / "data"
LABELS = ("支持", "證據不足", "矛盾")
CFEVER_LABEL = {"supports": 0, "NOT ENOUGH INFO": 1, "refutes": 2}
VITAMINC_LABEL = {"SUPPORTS": 0, "NOT ENOUGH INFO": 1, "REFUTES": 2}
VARIANT = str.maketrans("爲裏衆啓牀羣峯", "為裡眾啟床群峰")
MARK = "，。、；：？！（）「」『』《》〈〉“”‘’—…·"
# 越界題用。前者是收錄的公告談過的主題，出題時要避開；後者是公告從沒提過的名字
COVERED = re.compile(r"OpenAI|Anthropic|Google|DeepMind|ChatGPT|GPT|Claude|Gemini|國科會|國家科學|總統府|賴清德|人工智慧|人工智能|\bAI\b|沙崙|算力|谷歌", re.I)
SUBJECT = re.compile(r"Google DeepMind|OpenAI|Anthropic|Google|DeepMind|國科會|總統府|賴清德|國網中心|台大|臺大")
STRANGERS = dict(dev="聯合報 中央社 鴻海 聯發科 教育部 衛福部 華碩 中華電信 台積電 玉山銀行 公視 長庚醫院 奧特曼 百度 特斯拉".split(),
                 held="自由時報 中國時報 TVBS 鏡週刊 廣達 台達電 國泰金控 勞動部 交通部 金管會 馬偕醫院 成功大學 黃仁勳 馬斯克 騰訊 三星 索尼 台灣大哥大 誠品".split())


def tidy(text):
    """CFEVER 的標點前後都有空白，還混用異體字，先統一成平常的寫法。"""
    text = re.sub(rf"\s*([{MARK}])\s*", r"\1", text.translate(VARIANT))
    return re.sub(r"\s+", " ", re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)).strip()


def topic(title):
    return tidy(re.sub(r"_?\(.*?\)$", "", title).replace("_", " "))


def with_topic(title, sentence):
    """維基句子常省略主詞，補上頁名才知道在講誰。"""
    name = topic(title)
    return sentence if name in sentence else f"{name}：{sentence}"


def grams(text):
    text = re.sub(r"[^\w]", "", text.lower())
    return {text[i:i + 2] for i in range(len(text) - 1)}


def closest(claim, pages, titles, k=8):
    """在候選頁裡找用字最接近主張的句子。越少句子用到的字詞，分數越高（和 BM25 的 IDF 同理）。"""
    rows = [(t, int(i), s) for t in titles for i, s in pages.get(t, {}).items() if len(s) >= 6]
    if not rows:
        return []
    words, target, n = [grams(s) for *_, s in rows], grams(claim), len(rows)
    df = {g: sum(g in w for w in words) for g in target}
    scored = [(sum(math.log(1 + (n - df[g] + .5) / (df[g] + .5)) for g in target & w) / (1 + len(w) / 240)
               + (.5 if i == 0 else 0), t, i) for (t, i, _), w in zip(rows, words)]
    return [(t, i) for _, t, i in sorted(scored, reverse=True)[:k]]


def _titles(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(line)["id"] for line in f]


def _pages(wanted, path):
    found = {}
    with path.open(encoding="utf8") as f:
        for row in map(json.loads, f):
            if row["id"] in wanted:
                cells = (line.split("\t") for line in row["lines"].split("\n"))
                found[row["id"]] = {int(c[0]): tidy(c[1]) for c in cells if len(c) > 1 and c[0].isdigit() and c[1].strip()}
    return found


def _mentioned(claim, index, limit=8):
    """主張裡出現哪些維基頁名。被更長的名稱完全包住的不算。"""
    n = len(claim)
    spans = [(i, j) for i in range(n) for j in range(i + 2, min(n, i + 30) + 1) if claim[i:j] in index]
    longest = [s for s in spans if not any(a <= s[0] and s[1] <= b and b - a > s[1] - s[0] for a, b in spans)]
    titles = [t for i, j in sorted(longest, key=lambda s: s[0] - s[1]) for t in index[claim[i:j]][:4]]
    return list(dict.fromkeys(titles))[:limit]


def _assemble(job):
    row, pages = job
    gold = [[(e["page_title"], e["sentence_id"]) for e in g if e["page_title"]] for g in row["evidence"]]
    gold = [g for g in gold if g and all(i in pages.get(t, {}) for t, i in g)]
    known, near = {s for g in gold for s in g}, closest(row["claim"], pages, row["titles"])
    text = {s: with_topic(s[0], pages[s[0]][s[1]]) for s in known | set(near)}
    return dict(id=row["id"], label=CFEVER_LABEL[row["label"]], domain=row["domain"], claim=row["claim"],
                gold=[text[s] for s in gold[0]] if gold else [],
                near=[text[s] for s in near[:5]], other=[text[s] for s in near if s not in known][:4],
                page={text[s]: topic(s[0]) for s in text},
                page_found=any(all(t in row["titles"] for t, _ in g) for g in gold),
                sentence_found=any(set(g) <= set(near[:5]) for g in gold))


def build_cfever(folder=DATA / "cfever"):
    files = sorted(folder.glob("wiki-*.jsonl"))
    if len(files) != 24:
        raise SystemExit(f"需要 24 個維基檔，目前只有 {len(files)} 個；少了會讓人工證據對不上")
    with ProcessPoolExecutor(6) as pool:
        index = defaultdict(list)
        for titles in pool.map(_titles, files):
            for title in titles:
                if len(topic(title)) >= 2:
                    index[topic(title)].append(title)
        data = {}
        for split in ("train", "dev"):
            rows = [json.loads(line) for line in (folder / f"{split}.jsonl").open(encoding="utf8")]
            for row in rows:
                row["claim"] = tidy(row["claim"])
                row["titles"] = _mentioned(row["claim"], index)
            data[split] = rows
        need = {t for rows in data.values() for r in rows for t in r["titles"]}
        need |= {e["page_title"] for rows in data.values() for r in rows for g in r["evidence"] for e in g if e["page_title"]}
        pages = {}
        for part in pool.map(partial(_pages, need), files):
            pages.update(part)
        for split, rows in data.items():
            jobs = [(r, {t: pages[t] for t in {*r["titles"], *(e["page_title"] for g in r["evidence"] for e in g)} if t in pages})
                    for r in rows]
            with (folder / f"pairs-{split}.jsonl").open("w", encoding="utf8") as out:
                for row in pool.map(_assemble, jobs, chunksize=200):
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")


@cache
def cfever(split):
    """split：train 拿來訓練；tune 選門檻；test 只報成績。官方測試集沒有公開答案，所以把 dev 切兩半。"""
    path = DATA / "cfever" / f"pairs-{'train' if split == 'train' else 'dev'}.jsonl"
    if not path.exists():
        build_cfever()
    rows = [json.loads(line) for line in path.open(encoding="utf8")]
    if split == "train":
        return rows
    half = {"tune": 0, "test": 1}[split]
    return [r for r in rows if int(hashlib.sha256(str(r["id"]).encode()).hexdigest(), 16) % 2 == half]


def given_evidence(row):
    """已知正確證據的題型。證據不足題沒有正解，改用同主題最相近的句子，句數比照其他兩類。"""
    if row["gold"]:
        return row["gold"]
    n = random.Random(row["id"]).choices((1, 2, 3, 4), (.62, .27, .09, .02))[0]
    return row["near"][:n]


@cache
def xnli_cross(split, limit=None, premise="en"):
    """英文前提配繁中假設。訓練檔的中文是機器翻譯，測試檔是人工翻譯。premise="zh" 時前提也用中文。"""
    import duckdb
    from opencc import OpenCC
    read = "SELECT *, row_number() OVER () AS i FROM read_parquet('{}')"
    en, zh = (read.format((DATA / f"xnli/{lang}_{split}-00000-of-00001.parquet").as_posix()) for lang in ("en", "zh"))
    order = f"ORDER BY hash(i, {SEED}) LIMIT {limit}" if limit else "ORDER BY i"
    source = dict(en="e", zh="z")[premise]
    rows = duckdb.sql(f"SELECT {source}.premise, z.hypothesis, e.label FROM ({en}) e JOIN ({zh}) z USING (i) {order}").fetchall()
    convert = OpenCC("s2twp").convert
    read = (lambda text: tidy(convert(text))) if premise == "zh" else (lambda text: " ".join(text.split()))
    return [dict(evidence=read(p), claim=tidy(convert(h)), label=int(y)) for p, h, y in rows]


@cache
def vitaminc_cross(split):
    """英文證據配譯成繁中的主張。同一個 case 有兩個主張、兩份證據，互相對照。"""
    path = DATA / f"vitaminc/zh_{split}.jsonl"
    rows = [json.loads(line) for line in path.open(encoding="utf8")]
    with (DATA / f"vitaminc/{split}.jsonl").open(encoding="utf8") as f:
        page = {r["case_id"]: r["page"] for r in map(json.loads, f)}
    return [dict(case=c["case"], page=page[c["case"]], evidence=r["evidence"], claim=tidy(r["claim"]), label=VITAMINC_LABEL[r["label"]])
            for c in rows for r in c["rows"] if r["claim"]]


def titled(evidence, page, rng):
    """一半的題目在原文前面加上「來源｜標題」。上線時每段公告都帶著標題，訓練時就要看過這種寫法。"""
    source = rng.choice(("維基百科", "官方公告", "新聞稿", "Wikipedia", "News"))
    return f"{source}｜{page}\n{evidence}" if page and rng.random() < .5 else evidence


def unrelated(rows, count, rng, pool=30):
    """把主張配上別題的英文原文，正確答案一定是「證據不足」。

    搜尋撈回來的十段裡，大部分其實和主張無關。沒教過模型這件事，它會把無關的段落看成矛盾。
    每題從 30 份裡挑用字最接近的，才像搜尋真的會撈到的段落；但太像的不要，那可能是同一頁的另一個版本。
    """
    words = [set(re.findall(r"[a-z0-9]+", r["evidence"].lower())) for r in rows]
    out = []
    for i in rng.sample(range(len(rows)), count):
        alike = [(len(words[i] & words[j]) / max(len(words[i] | words[j]), 1), j) for j in rng.sample(range(len(rows)), pool)]
        near, j = max((x for x in alike if x[0] < .5), default=(0, None))
        if j is not None:
            out.append((rows[j]["evidence"], rows[i]["claim"], 1))
    return out


def outside(split, own):
    """越界題：公告從來沒談過的事，正確答案一律是「證據不足」。回傳 {題組: [句子]}。

    AI 題庫的「證據不足」題都是從收錄的公告延伸出來的，考不出「問了一件完全沒收錄的事」會怎樣。
    句子都是真人寫的：維基新聞的開頭三句，和 CFEVER 裡談維基百科的主張。最後一組把題庫（own）的主角換成公告沒提過的名字。
    """
    from newsbrief.claims import NAME, split_sentences
    from newsbrief.retrieve import load_articles
    held = split == "held"

    def half(texts, keep, count):
        """挑長短適中、一句就說完的敘述句。開發組和保留組各拿一半，不會重複。"""
        good = sorted({t for t in texts if 12 <= len(t) <= 70 and keep(t) and len(split_sentences(t)) == 1 and not re.search(r"[？?！!]", t)})
        random.Random(SEED).shuffle(good)
        return good[held::2][:count]

    first = [s[:3] for body in load_articles().body if (s := split_sentences(re.sub(r"^【[^】]*】", "", body.strip())))]
    wiki = [r["claim"] for part in ("train", "tune", "test") for r in cfever(part)]
    names, ours = STRANGERS[split], [r["claim"] for r in own if len(set(SUBJECT.findall(r["claim"]))) == 1]
    far = lambda t: not COVERED.search(t) and not NAME.search(t)
    return {"沒收錄的主角（新聞）": half([s[0] for s in first], far, 200), "沒收錄的主角（維基）": half(wiki, far, 200),
            "有收錄的公司，沒談過的事（新聞）": half([t for s in first for t in s], NAME.search, 200),
            "有收錄的公司，沒談過的事（維基）": half(wiki, NAME.search, 100),
            "題庫換主角": [SUBJECT.sub(names[i % len(names)], t) for i, t in enumerate(ours)]}


if __name__ == "__main__":
    build_cfever()
    for name in ("train", "tune", "test"):
        rows = cfever(name)
        judged = [r for r in rows if r["gold"]]
        print(name, len(rows), "題；頁面召回", round(sum(r["page_found"] for r in judged) / len(judged), 4),
              "句子 Recall@5", round(sum(r["sentence_found"] for r in judged) / len(judged), 4))
