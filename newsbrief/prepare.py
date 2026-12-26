"""步驟 1：把中文維基新聞的原始檔清理成文章表與「相關新聞」表。

執行：python -m newsbrief.prepare
"""
import bz2
import hashlib
import re
import xml.etree.ElementTree as ET
from collections import Counter
from multiprocessing import Pool

import duckdb
import mwparserfromhell
from opencc import OpenCC

from .config import DB, DUMP, DUMP_SHA1, VECTORS

# 報紙標題彙整、天氣預報、每日新聞彙整：一頁塞了很多則，標題和內文對不起來。愚人節特輯則是假新聞
DIGEST = re.compile(r"頭條|头条|天氣|天气|愚人|\d{4}年\d{1,2}月\d{1,2}日(?:新聞|新闻|簡訊|简讯)")
HEADING = re.compile(r"^=+\s*(.*?)\s*=+\s*$", re.M)
DATE = re.compile(r"\{\{\s*date\s*\|\s*(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", re.I)
CATEGORY = re.compile(r"\[\[\s*(?:Category|分类|分類)\s*:\s*([^\]|{}]+)", re.I)
RELATED_HEADING = re.compile(r"相關新聞|相关新闻|相關報導|相关报道|[伸延]{2}[閱阅][讀读]|[參参][見见看]|相關文章")
RELATED_TEMPLATE = re.compile(r"\{\{\s*wikinews\s*\|[^}]*?title\s*=\s*([^|}]+)", re.I)
LINK = re.compile(r"\[\[([^\]|#:]+)(?=[\]|#])")  # 含冒號的是分類、檔案或跨站連結，不要
VARIANT = re.compile(r"-\{(.*?)\}-", re.S)  # 維基的地區用詞轉換：-{zh-cn:网络;zh-tw:網路}-

# 編輯桌分類。維基新聞的標籤很細（例如「香港嘉禾大廈五級火警」），標籤包含關鍵字就歸到該類。
DESKS = {
    "政治外交": "政治 外交 選舉 大選 人權 台灣問題 國安法 國際關係 兩岸關係 立法會 立法院 國民黨 共產黨 進步黨 軍事 衝突 入侵",
    "財經": "財經 經濟 金融 商業 股市 企業 貿易 房地產 債危機",
    "社會法治": "社會 法治 法律 犯罪 罪案 司法 警察 槍擊 自殺",
    "災難事故": "災 地震 事故 火警 大火 颱風 熱帶氣旋 空難 海難 礦難 爆炸 塌樓 意外",
    "科技": "科技 互聯網 網際網路 科學 太空 航天 電腦 人工智慧 人工智能 微軟 谷歌 Google Apple 晶片 天文",
    "體育": "體育 足球 籃球 棒球 職棒 高爾夫 網球 奧運 奧林匹克 羽毛球 田徑 游泳 自由車 馬拉松比賽 NBA 賽馬",
    "健康": "健康 醫療 醫學 衛生 肺炎 疫情 傳染病 COVID 流感 疫苗 食物安全",
    "文化娛樂": "文化 娛樂 電影 音樂 藝術 電視 宗教 天主教 基督教 佛教 文學 美術 書展 遊戲 節日",
}


def to_desks(tags):
    return sorted(d for d, words in DESKS.items() if any(w in t for t in tags for w in words.split()))


def read_pages(path):
    """逐頁讀取，不把整個檔案載入記憶體。"""
    with bz2.open(path) as f:
        for _, el in ET.iterparse(f):
            if not el.tag.endswith("}page"):
                continue
            if el.findtext("{*}ns") == "0":
                redirect = el.find("{*}redirect")
                yield (el.findtext("{*}title"),
                       redirect.get("title") if redirect is not None else None,
                       el.findtext("{*}revision/{*}text") or "")
            el.clear()


def pick_taiwan(match):
    """-{zh-cn:甲;zh-tw:乙}- 只留下台灣用詞；沒有就退回繁體或第一個選項。"""
    options = dict(re.findall(r"(zh-\w+)\s*:\s*([^;}]*)", match.group(1)))
    if not options:
        return match.group(1).split("|")[-1]
    return options.get("zh-tw") or options.get("zh-hant") or options.get("zh-hk") or next(iter(options.values()))


def parse_page(page):
    """單頁 → (標題, 日期, 內文, 標籤, 相關標題)。不是一般新聞就回傳 None。"""
    title, _, raw = page
    if "{{headline" in raw.lower() or DIGEST.search(title):
        return None
    date = DATE.search(raw)
    if not date:
        return None

    headings = list(HEADING.finditer(raw))
    related = RELATED_TEMPLATE.findall(raw)
    for i, h in enumerate(headings):
        if RELATED_HEADING.search(h.group(1)):
            end = headings[i + 1].start() if i + 1 < len(headings) else len(raw)
            related += LINK.findall(raw[h.end():end])

    # 內文只取第一個小標題之前。「相關新聞」是評估用的答案，留在內文裡會洩題。
    body = raw[:headings[0].start()] if headings else raw
    body = re.sub(r"\[\[\s*(?:File|Image|Category|文件|檔案|圖像|图像|分类|分類)\s*:[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]", "", body, flags=re.I)
    body = VARIANT.sub(pick_taiwan, body)
    body = re.sub(r"\[\[|\]\]", "", mwparserfromhell.parse(body).strip_code())  # 原稿漏寫的括號一併清掉
    body = re.sub(r"[ \t\u3000]+", " ", re.sub(r"\n\s*\n+", "\n", body)).strip()
    if len(body) < 60:
        return None
    y, m, d = map(int, date.groups())
    return title, f"{y:04d}-{m:02d}-{d:02d}", body, CATEGORY.findall(raw), [r.strip() for r in related]


class ToTraditional:
    """逐段判斷，只轉換以簡體為主的段落。已是繁體的不動，避免「皇后」變「皇後」。"""

    def __init__(self, texts):
        chars = "".join(sorted(set("".join(texts))))
        s2t, t2s = OpenCC("s2t"), OpenCC("t2s")
        self.simplified = {c for c in chars if s2t.convert(c) != c}
        self.traditional = {c for c in chars if t2s.convert(c) != c}
        self.cc = OpenCC("s2tw")

    def __call__(self, text):
        # 「臺」統一成「台」。不統一的話，搜尋「台灣」會漏掉寫成「臺灣」的報導。
        return "\n".join(map(self._paragraph, text.split("\n"))).replace("臺", "台")

    def _paragraph(self, text):
        n = Counter(text)
        s = sum(n[c] for c in self.simplified & n.keys())
        t = sum(n[c] for c in self.traditional & n.keys())
        return self.cc.convert(text) if s > t else text


_convert = None


def _init(converter):
    global _convert
    _convert = converter


def _convert_article(a):
    title, date, body, tags, related = a
    return (_convert(title), date, _convert(body),
            [_convert(t.strip()) for t in tags], related, title)


def main():
    if hashlib.sha1(DUMP.read_bytes()).hexdigest() != DUMP_SHA1:
        raise SystemExit("原始檔和指定版本不同，請重新下載")
    pages = list(read_pages(DUMP))
    redirects = {t: r for t, r, _ in pages if r}
    with Pool(6) as pool:
        parsed = [a for a in pool.imap(parse_page, [p for p in pages if not p[1]], 200) if a]
    converter = ToTraditional(a[0] + a[2] for a in parsed)
    with Pool(6, _init, (converter,)) as pool:
        parsed = pool.map(_convert_article, parsed, 100)
    parsed.sort(key=lambda a: (a[1], a[0]))

    id_of = {a[5]: i for i, a in enumerate(parsed)}
    articles, links = [], set()
    for i, (title, date, body, tags, related, _) in enumerate(parsed):
        articles.append((i, title, date, body, to_desks(tags)))
        for r in related:
            j = id_of.get(redirects.get(r, r))
            if j is not None and j != i:
                links.add((i, j))

    DB.unlink(missing_ok=True)
    VECTORS.unlink(missing_ok=True)  # 文章變了，舊向量就不能用
    with duckdb.connect(str(DB)) as con:
        con.execute("CREATE TABLE articles(id INT, title TEXT, date DATE, body TEXT, desks TEXT[])")
        con.execute("CREATE TABLE related(src INT, dst INT)")
        con.executemany("INSERT INTO articles VALUES (?,?,?,?,?)", articles)
        con.executemany("INSERT INTO related VALUES (?,?)", sorted(links))
    print(f"文章 {len(articles)} 篇，相關新聞連結 {len(links)} 條，資料存到 {DB}")


if __name__ == "__main__":
    main()
