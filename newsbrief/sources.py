"""查證第一步：抓官方公告，整理成有日期、有版本的證據。

三條規矩：
1. 只抓 SITES 裡的網站，而且先問過 robots.txt。
2. 讀不到發布日就不收。查證只能用「當時已經公布」的資料，日期錯了，整個判斷就錯了。
3. 網頁可能事後修改。內容一變就是新版本，舊版本保留，之後才說得清楚當時根據哪一版。

執行：python -m newsbrief.sources             抓 WATCH 清單，順便檢查舊公告有沒有被改過
     python -m newsbrief.sources --days 2    再加上官方 RSS 最近 2 天的新公告（排程用這個）
     python -m newsbrief.sources 網址 ...     只抓指定公告
"""
import argparse
import hashlib
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import cache
from urllib.parse import urldefrag, urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup
from defusedxml import ElementTree

AGENT = "NewsBrief/2.0 (fact-check reader)"
MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
ENGLISH_DATE = re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? (\d{1,2}), (20\d\d)\b")
ROC_DATE = re.compile(r"(1\d\d)年(\d{1,2})月(\d{1,2})日")
ISO_DATE = re.compile(r"(?<!\d)(20\d\d)[-/年](\d{1,2})[-/月](\d{1,2})(?!\d)")


@dataclass(frozen=True)
class Site:
    publisher: str
    kind: str        # official：官方原文，可以當證據。media：媒體報導，只能當線索
    body: str        # 內文所在的 CSS 選擇器
    dated: str       # 發布日看哪裡。不能一律相信 metadata：總統府頁面的 metadata 寫的是 2017 年
    pause: float = 1.0


SITES = {
    "www.anthropic.com": Site("Anthropic", "official", "article", "meta"),
    "openai.com": Site("OpenAI", "official", "main article", "english"),
    "help.openai.com": Site("OpenAI", "official", "article", "sections"),
    "blog.google": Site("Google", "official", "article", "meta"),
    "deepmind.google": Site("Google DeepMind", "official", "article.uni-article-wrapper, main > section .rich-text", "meta"),   # 兩種版型
    "www.president.gov.tw": Site("總統府", "official", ".article1", "roc"),
    "www.nstc.gov.tw": Site("國科會", "official", "#articleContent", "iso"),
    "www.ithome.com.tw": Site("iThome", "media", ".content-summary, .field-name-body", "iso", 10.0),
}
FEEDS = ("https://openai.com/news/rss.xml", "https://blog.google/rss/", "https://deepmind.google/blog/rss.xml")
WATCH = (
    "https://www.anthropic.com/news/expanding-safeguards-ai-research",
    "https://www.anthropic.com/news/piloting-a-speed-limit",
    "https://www.anthropic.com/news/joint-statement-cryptography",
    "https://help.openai.com/en/articles/9624314-model-release-notes",
    "https://openai.com/index/opening-an-openai-office-in-canada",
    "https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-live-gemini-4-live-translate/",
    "https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-helium/",
    "https://blog.google/innovation-and-ai/models-and-research/quantum-computing/google-quantum-computer-mit/",
    "https://www.president.gov.tw/News/40523",
    "https://www.nstc.gov.tw/folksonomy/detail/a27a3d63-e4c9-4436-9d86-ac1756226cd2?l=ch",
    "https://www.nstc.gov.tw/folksonomy/detail/ee59a1b4-1289-484a-9d85-b2dab393b4a4?l=ch",
    "https://www.nstc.gov.tw/folksonomy/detail/a8e4eddb-0c28-4bba-9228-29ebf47a5144?l=ch",
)
# 導覽、分享按鈕、電子報廣告、相關文章，還有 Google 頁面上「AI 生成的摘要」。AI 摘要不是官方原文，不能當證據。
NOISE = ("script, style, noscript, svg, nav, header nav, footer, form, button, figure figcaption, "
         ".uni-ai-summary, section[class*=newsletter], uni-related-articles, a:has(time), [aria-hidden=true]")


@dataclass
class Document:
    url: str
    publisher: str
    kind: str
    title: str
    published: date
    paragraphs: list = field(repr=False)

    @property
    def digest(self):
        """內容指紋。文字完全相同，指紋就相同；改一個字就不同。"""
        return hashlib.sha256("\n".join([self.title, *self.paragraphs]).encode()).hexdigest()


def clean(text):
    return " ".join(text.replace("\u2060", "").split())


def paragraphs(node):
    """依序取出段落與清單項目。小標題前面加 #，之後當成段落的上下文，本身不算證據。"""
    out = []
    for tag in node.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        if tag.name == "li" and tag.find(["p", "li"]):       # 裡面還有段落，交給裡面那層處理
            continue
        text = re.sub(r"\s+([.,;:!?%)\]])", r"\1", clean(tag.get_text(" ")))
        if len(text) < 8 or tag.name == "p" and (ENGLISH_DATE.fullmatch(text) or text.startswith("發布日期")):
            continue                                         # 國科會的發布日期那段還有承辦人電話，和查證無關，不存
        text = "# " + text if tag.name.startswith("h") else text
        if text not in out[-3:]:
            out.append(text)
    return out


def published_on(rule, soup, hint=None):
    """依網站各自的規則讀發布日。讀不到就用 RSS 給的日期，再沒有就回傳 None。"""
    text = clean(soup.get_text(" "))
    if rule == "meta":
        tag = soup.find("meta", property="article:published_time")
        found = tag and ISO_DATE.search((tag.get("content") or "")[:10])
        return date(*map(int, found.groups())) if found else hint
    if rule == "roc" and (found := ROC_DATE.search(text)):
        year, month, day = map(int, found.groups())
        return date(year + 1911, month, day)
    if rule == "iso" and (found := ISO_DATE.search(text)):
        return date(*map(int, found.groups()))
    if rule == "english" and (found := ENGLISH_DATE.search(text)):
        return date(int(found[3]), MONTHS[found[1].lower()], int(found[2]))
    return hint


def title_of(soup):
    tag = soup.find("meta", property="og:title")
    text = clean(tag.get("content") or "") if tag else ""
    if len(text) < 8:                                          # 總統府每一頁的 og:title 都只寫「總統府新聞」
        text = clean(soup.title.get_text() if soup.title else "")
    text = re.sub(r"^.*?-新聞資料-", "", text)                  # 國科會：機關名稱放在標題前面
    return re.sub(r"(-總統府新聞-.*|\s[|\\]\s*(OpenAI|Anthropic|iThome).*)$", "", text).strip()


def parse(url, html, hint=None):
    """把一頁變成 [Document]。OpenAI 的更新紀錄把很多天寫在同一頁，要按日期拆開。"""
    site = SITES[urlsplit(url).netloc]
    soup = BeautifulSoup(html, "lxml")
    title, stamp = title_of(soup), None if site.dated == "sections" else published_on(site.dated, soup, hint)
    for tag in soup.select(NOISE):
        tag.decompose()
    body = BeautifulSoup("".join(str(n) for n in soup.select(site.body)), "lxml")
    if site.dated != "sections":
        rows = [p for p in paragraphs(body) if p != "# " + title]
        return [Document(url, site.publisher, site.kind, title, stamp, rows)] if stamp and rows else []
    found, day = {}, None
    for text in paragraphs(body):
        match = ENGLISH_DATE.fullmatch(text.removeprefix("# "))
        if match:
            day = date(int(match[3]), MONTHS[match[1].lower()], int(match[2]))
        elif day:
            found.setdefault(day, []).append(text)
    return [Document(f"{url}#{day}", site.publisher, site.kind, f"{title} {day}", day, rows)
            for day, rows in found.items()]


@cache
def robots(origin):
    """robots.txt 是網站寫給程式看的告示：哪些頁面歡迎讀、要隔多久。沒有這個檔代表沒有限制。"""
    rules = RobotFileParser()
    reply = httpx.get(origin + "/robots.txt", timeout=15, follow_redirects=True, headers={"User-Agent": AGENT})
    rules.parse(reply.text.splitlines() if reply.status_code == 200 else [])
    return rules


def download(url, limit=4_000_000):
    target = urlsplit(url)
    if target.scheme != "https" or target.netloc not in SITES:
        raise ValueError(f"不在來源清單：{target.netloc}")
    if not robots(f"https://{target.netloc}").can_fetch(AGENT, url):
        raise ValueError(f"網站不允許程式讀取：{url}")
    with httpx.stream("GET", url, timeout=20, headers={"User-Agent": AGENT}, follow_redirects=True) as reply:
        reply.raise_for_status()
        if reply.url.host not in SITES:
            raise ValueError(f"被轉到清單以外的網站：{reply.url.host}")
        body = bytearray()
        for part in reply.iter_bytes():
            body.extend(part)
            if len(body) > limit:
                raise ValueError("頁面太大")
    return bytes(body)


def discover(read=None, since=None, status=None):
    """從官方 RSS 找新公告，回傳 {網址: 發布日}。status 會記下每個 RSS 這次讀不讀得到，給監控用。"""
    read = read or (lambda url: httpx.get(url, timeout=20, headers={"User-Agent": AGENT}, follow_redirects=True).content)
    found, status = {}, {} if status is None else status
    for feed in FEEDS:
        name = f"{urlsplit(feed).netloc} RSS"
        try:
            items = ElementTree.fromstring(read(feed)).findall(".//item")
            if not items:                                      # 讀得到檔案卻沒有內容，通常是格式改了
                raise ValueError("沒有任何項目")
        except (httpx.HTTPError, ElementTree.ParseError, ValueError) as error:
            print("來源暫時讀不到", feed, type(error).__name__, file=sys.stderr)
            status[name] = (1, 1, 0)
            continue
        status[name] = (1, 0, 0)
        for item in items:
            url = urldefrag((item.findtext("link") or "").strip()).url
            stamp = item.findtext("pubDate")
            if urlsplit(url).netloc in SITES and stamp:
                day = parsedate_to_datetime(stamp).date()
                if since is None or day >= since:
                    found[url] = day
    return found


def collect(ledger, urls=WATCH, read=download, hints=None, status=None):
    """逐頁抓取並存檔。一個來源失敗不影響其他來源，也不會蓋掉已經存好的版本。

    最後把每個網站讀了幾頁、失敗幾頁、有幾份新版本記進紀錄本，監控就靠這份帳發現來源斷線。
    """
    report, sites = dict(new=0, same=0, failed=[]), dict(status or {})
    for i, url in enumerate(urls):
        site, new = urlsplit(url).netloc, 0
        pages, failed, added = sites.get(site, (0, 0, 0))
        try:
            documents = parse(url, read(url), (hints or {}).get(url))
            if not documents:
                raise ValueError("讀不到內文或發布日")
            for document in documents:
                new += ledger.keep(document, datetime.now(timezone.utc))
            report["new"] += new
            report["same"] += len(documents) - new
        except (httpx.HTTPError, ValueError, KeyError) as error:
            report["failed"].append((url, str(error)[:120]))
            failed += 1
        sites[site] = (pages + 1, failed, added + new)
        if read is download and i + 1 < len(urls):
            time.sleep(SITES[site].pause if site in SITES else 1)
    ledger.log_run(sites)
    return report


if __name__ == "__main__":
    from .ledger import Ledger
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("urls", nargs="*", help="只抓這些公告")
    p.add_argument("--days", type=int, default=0, help="再加上官方 RSS 最近幾天的新公告")
    args = p.parse_args()
    feeds = {}
    news = discover(since=date.today() - timedelta(args.days), status=feeds) if args.days else {}
    pages = list(dict.fromkeys([*(args.urls or WATCH), *news]))
    result = collect(Ledger(), pages, hints=news, status=feeds)
    print("讀了", len(pages), "頁；新版本", result["new"], "內容沒變", result["same"], "失敗", len(result["failed"]))
    for url, reason in result["failed"]:
        print("  ", url, reason)
    raise SystemExit(len(result["failed"]) * 2 > len(pages))      # 少數幾頁讀不到很正常，超過一半才算出事
