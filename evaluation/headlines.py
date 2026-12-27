"""收真實的新聞標題，用來量「冤枉率」：可靠媒體報導的事，官方公告幾乎不可能和它相反，被說成矛盾就是冤枉。

好處是不需要人工標答案，而且句型和主題都是記者真的會寫的，不是我想像出來的考題。

只讀各家公開提供的 RSS（給人訂閱用的清單），抓之前先問 robots.txt。只留標題、日期、來源，存在 data/，不隨專案公開。
標題分兩半：一半拿來看錯在哪裡、改規則；另一半封存，全部定案後才考。每次抓到的都不同，所以檔案已經有了就不覆寫。

執行：python -m evaluation.headlines        約 2 分鐘，寫到 data/headlines.json
"""
import json
import random
import re
import sys
import time
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

import httpx
from defusedxml import ElementTree

from newsbrief.sources import AGENT, robots
from .eval_claims import HEADLINES

FEEDS = ["https://www.ithome.com.tw/rss", "https://feeds.feedburner.com/rsscna/technology", "https://feeds.feedburner.com/rsscna/politics",
         "https://feeds.feedburner.com/rsscna/finance", "https://www.inside.com.tw/feed/rss", "https://news.pts.org.tw/xml/newsfeed.xml"]
FEEDS += [f"https://technews.tw/tag/{tag}/feed/?paged={page}" for tag in ("openai", "google", "anthropic", "chatgpt", "gemini", "claude", "deepmind") for page in range(1, 6)]
OURS = re.compile(r"OpenAI|Anthropic|Google|谷歌|DeepMind|ChatGPT|Claude|Gemini|國科會|國網中心|總統府|賴清德|賴總統")      # 有收錄公告的機構
SINCE = "2026-11-01"


def day_of(text):
    try:
        return parsedate_to_datetime(text).date().isoformat()                    # 例：Fri, 25 Dec 2026 09:00:00 +0800
    except (TypeError, ValueError):
        found = re.search(r"20\d\d-\d\d-\d\d", text)
        return found[0] if found else ""


def main():
    if HEADLINES.exists():
        raise SystemExit(f"{HEADLINES} 已經有了。封存的那一半只能考一次，要重收請先把舊檔改名。")
    rows = {}
    for url in FEEDS:
        if not robots(f"https://{urlsplit(url).netloc}").can_fetch(AGENT, url):
            print("對方不歡迎程式讀取，跳過", url)
            continue
        try:
            root = ElementTree.fromstring(httpx.get(url, timeout=15, follow_redirects=True, headers={"User-Agent": AGENT}).raise_for_status().content)
        except (httpx.HTTPError, ElementTree.ParseError) as error:                # 一個來源壞掉不影響其他的
            print("讀不到，跳過", url, type(error).__name__)
            continue
        for item in root.findall(".//{*}item") + root.findall("{*}entry"):
            title = " ".join((item.findtext("{*}title") or "").split())
            rows.setdefault(title, dict(title=title, day=day_of(item.findtext("{*}pubDate") or item.findtext("{*}updated") or ""), source=urlsplit(url).netloc))
        time.sleep(1)                                                             # 每次隔一秒，不要造成對方負擔
    kept = sorted((r for r in rows.values() if r["day"] >= SINCE and OURS.search(r["title"])), key=lambda r: r["title"])
    random.Random(5).shuffle(kept)
    half = len(kept) // 2
    HEADLINES.write_text(json.dumps(dict(dev=kept[:half], held=kept[half:]), ensure_ascii=False, indent=0), encoding="utf8")
    print(f"共 {len(rows)} 則，提到收錄機構的有 {len(kept)} 則：{half} 則拿來看，{len(kept) - half} 則封存")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
