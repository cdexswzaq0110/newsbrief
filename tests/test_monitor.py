"""監控與總覽頁。用模擬的編輯部，先讓一切正常，再故意弄壞一件事。"""
from datetime import date, datetime, timedelta, timezone

import httpx
import pytest

from evaluation.simulate_desk import FAULTS, World
from newsbrief import monitor, sources
from newsbrief.dashboard import never_covered, summary
from newsbrief.monitor import GREEN, GREY, RED, YELLOW, drift, inspect, load, settle

START = datetime(2026, 10, 5, 0, 30, tzinfo=timezone.utc)
BAD = (YELLOW, RED)


def lights(world, now):
    return {r["name"]: r["level"] for r in inspect(load(world, now))}


def test_normal_newsroom_has_no_red_light():
    assert RED not in lights(World(1, START, 42), START + timedelta(days=42)).values()


@pytest.mark.parametrize("fault, expected", FAULTS.items())
def test_every_kind_of_trouble_is_noticed_within_two_weeks(fault, expected):
    broken = START + timedelta(days=42)
    world = World(3, START, 56, fault, broken)
    assert any(lights(world, broken + timedelta(hours=h)).get(name) in BAD for h in range(12, 14 * 24 + 1, 12) for name in expected)


def test_new_office_with_little_data_is_grey_not_red():
    """剛上線只查了幾句，不能因為錯了一句就說錯誤率 50%。"""
    world = World(1, START, 1, per_day=8)
    found = lights(world, START + timedelta(days=1))
    assert found["錯誤支持變多"] == found["答案比例變了"] == found["查證變慢"] == GREY


def test_same_mix_in_a_small_sample_is_not_drift():
    psi, chance = drift(["支持"] * 40 + ["矛盾"] * 60, ["支持"] * 5 + ["矛盾"] * 5)
    assert psi < .1 and chance > .3
    psi, chance = drift(["支持"] * 400 + ["矛盾"] * 600, ["支持"] * 800 + ["矛盾"] * 200)
    assert psi > .2 and chance < .001


def report(level):
    return [dict(name="來源斷線", level=level, message="OpenAI 的公告已經 5 小時讀不到", harm="新公告進不來", look="看錯誤訊息")]


def test_alert_speaks_once_then_again_when_it_changes(book):
    said = []
    for hour, level in enumerate((GREEN, YELLOW, YELLOW, GREY, RED, RED, GREEN, GREEN)):
        settle(book, report(level), START + timedelta(hours=hour), said.append)
    assert [s[1:3] for s in said] == ["黃燈", "紅燈", "恢復"] and book.alerts() == []       # 灰燈代表不知道，不能當成恢復


def test_alert_that_could_not_be_sent_is_tried_again(book):
    def broken_network(text):
        raise httpx.ConnectError("連不上")
    with pytest.raises(httpx.ConnectError):
        settle(book, report(RED), START, broken_network)
    said = []
    settle(book, report(RED), START, said.append)
    assert len(said) == 1 and book.alerts()[0]["level"] == RED


def test_webhook_gets_plain_text(monkeypatch):
    sent = []
    monkeypatch.setenv("NEWS_ALERT_WEBHOOK", "https://chat.example.com/hook")
    monkeypatch.setattr(monitor.httpx, "post", lambda url, **k: sent.append((url, k["json"])) or httpx.Response(200, request=httpx.Request("POST", url)))
    monitor.notify("【紅燈】來源斷線")
    assert sent == [("https://chat.example.com/hook", {"text": "【紅燈】來源斷線"})]


def test_every_collection_is_logged_even_when_a_site_fails(book):
    good = """<meta property="article:published_time" content="2026-12-18"><meta property="og:title" content="Expanding our safeguards"><article><p>We will block research on pretraining.</p></article>"""
    pages = {"https://www.anthropic.com/news/a": good, "https://openai.com/index/b": "<html></html>"}
    sources.collect(book, pages, read=pages.get, status={"openai.com RSS": (1, 0, 0)})
    now = datetime.now(timezone.utc)
    runs = {r["site"]: (r["pages"], r["failed"], r["added"]) for r in book.history(now, monitor.RECENT, monitor.BASE)["runs"]}
    assert runs == {"openai.com RSS": (1, 0, 0), "www.anthropic.com": (1, 0, 1), "openai.com": (1, 1, 0)}


def test_empty_news_list_counts_as_failure():
    """RSS 讀得到卻沒有內容，通常是格式改了，不能當成今天沒新聞。"""
    status = {}
    assert sources.discover(lambda url: b"<rss><channel></channel></rss>", status=status) == {} and set(status.values()) == {(1, 1, 0)}


def test_half_a_page_is_noticed_and_clears_after_the_fix(book):
    page = lambda n: sources.Document("https://openai.com/index/a", "OpenAI", "official", "公告", date(2026, 12, 18), ["公告內文的其中一句話。" * n])
    now = datetime(2026, 12, 26, tzinfo=timezone.utc)
    level = lambda: next(r["level"] for r in inspect(load(book, now)) if r["name"] == "網站改版")
    seen = []
    for n in (30, 12, 31):                                    # 正常、改版後只抓到一部分、修好
        book.keep(page(n), now - timedelta(hours=1))
        seen.append(level())
    assert seen == [GREEN, RED, GREEN]


def test_summary_counts_taipei_days_and_only_confirmed_errors(book):
    now = datetime(2026, 12, 21, 1, 0, tzinfo=timezone.utc)                                 # 台北 12/21 星期一 09:00
    rows = [dict(claim="Microsoft 推出新模型。", verdict=v, support=0, refute=0, reason="") for v in ("矛盾", "矛盾", "支持", "證據不足")]
    book.record(date(2026, 12, 21), "test", 1.0, rows)
    with book.connect() as db:                                                              # 台北 12/21 凌晨，UTC 還是 12/20
        book._run(db, "UPDATE checks SET created = ?", (datetime(2026, 12, 20, 17, 0, tzinfo=timezone.utc),))
    for row, decision in zip(rows, ("矛盾", "支持", "矛盾")):
        book.review(row["id"], decision)
    page = summary(book, now)
    assert [n["value"] for n in page["numbers"]] == [4, 1, 33, 1]                           # 查 4 句、擋下 1 個、同意 1/3、亂背書 1
    assert page["weeks"] == [dict(week="2026-12-21", claims=4, reviewed=3, agreed=1, caught=1, false_support=1)]
    assert page["wanted"] == [] and not page["simulated"]                                   # 只問過一次，不算常問


def test_only_names_asked_often_are_suggested():
    ask = lambda name, n: [dict(claim=f"{name} 推出新模型。", verdict="證據不足")] * n
    documents = [dict(title="Gemini 4 發表", body="Google 推出 Gemini 4。")]
    assert never_covered(ask("Mistral", 5) + ask("Cohere", 4) + ask("Gemini", 9), documents) == [dict(name="Mistral", claims=5)]
