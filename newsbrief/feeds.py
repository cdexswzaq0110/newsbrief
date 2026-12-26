"""只讀指定來源的公開標題與連結，絕不把即時線索當成已證實的舊聞。"""
import json
import os
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import httpx
from defusedxml import ElementTree
from .config import RUNTIME

SOURCES = {
    "公視": ("https://news.pts.org.tw/xml/newsfeed.xml", "news.pts.org.tw"),
    "BBC 中文": ("https://feeds.bbci.co.uk/zhongwen/trad/rss.xml", "www.bbc.com"),
}
CACHE = RUNTIME / "feeds.json"


def parse(source, content):
    root = ElementTree.fromstring(content)
    items = {}
    for entry in root.findall(".//{*}item") + root.findall("{*}entry"):
        title = " ".join((entry.findtext("{*}title") or "").split())
        link = entry.find("{*}link")
        if link is None or not title:
            continue
        url = (link.get("href") or link.text or "").strip()
        try:
            target = urlsplit(url)
            if target.scheme != "https" or target.netloc != SOURCES[source][1]:
                continue
            stamp = entry.findtext("{*}updated")
            date = datetime.fromisoformat(stamp) if stamp else parsedate_to_datetime(entry.findtext("{*}pubDate") or "")
            if not date.tzinfo:
                continue
            if source == "BBC 中文":
                url = target._replace(query="", fragment="").geturl()
            items[url] = dict(title=title[:300], url=url, source=source,
                              time=date.astimezone(timezone.utc).isoformat())
        except (ValueError, TypeError, OverflowError):
            continue
    if not items:
        raise ValueError("來源沒有可用資料")
    return sorted(items.values(), key=lambda row: row["time"], reverse=True)[:50]


def fetch(url):
    with httpx.stream("GET", url, timeout=10, headers={"User-Agent": "NewsBrief/1.0 (RSS reader)"}) as response:
        response.raise_for_status()
        body = bytearray()
        for part in response.iter_bytes():
            body.extend(part)
            if len(body) > 4_000_000:
                raise ValueError("來源檔案太大")
        return bytes(body)


def read_cache(path=CACHE):
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def refresh(path=CACHE, download=fetch):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = read_cache(path)
    for name, (url, _) in SOURCES.items():
        try:
            entries = parse(name, download(url))
            data[name] = dict(items=entries, fetched=datetime.now(timezone.utc).isoformat(), failed=False)
        except (ValueError, httpx.HTTPError, ElementTree.ParseError, OSError, LookupError):
            data.setdefault(name, dict(items=[], fetched=None))["failed"] = True
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf8") as out:
        json.dump(data, out, ensure_ascii=False)
    os.replace(out.name, path)
    return data


if __name__ == "__main__":
    state = refresh()
    for name, info in state.items():
        print(name, len(info["items"]), "失敗，保留快取" if info["failed"] else "成功")
    if any(info["failed"] for info in state.values()):
        raise SystemExit(1)
