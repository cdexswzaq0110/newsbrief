"""查證流程的失敗情境。不連網、不需要模型：網頁用縮小版，模型用假的。"""
import dataclasses
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from newsbrief import sources
from newsbrief.claims import extract
from newsbrief.evidence import EvidenceIndex, split
from newsbrief.facts import mentioned_date, missing_names, missing_numbers
from newsbrief.judge import REFUTED, SUPPORTED, UNKNOWN, Judge
from newsbrief.ledger import Ledger

NOW = datetime(2026, 12, 26, tzinfo=timezone.utc)
ANTHROPIC = """<html><head><meta property="article:published_time" content="2026-12-18T00:00:00Z">
<meta property="og:title" content="Expanding our safeguards"></head><body><nav><p>Products and pricing for everyone</p></nav>
<article><h1>Expanding our safeguards</h1><h3>What we are doing</h3>
<p>We will block research on pretraining.  We aren’t blocking all AI research.</p><p>Policy</p></article></body></html>"""
NOTES = """<html><head><meta property="og:title" content="Model Release Notes"></head><body><article>
<h1>December 23, 2026</h1><h2>Retiring GPT-5.6 Sol</h2><p>We have retired GPT-5.6 Sol. This doesn’t affect the API.</p>
<h1>November 23, 2026</h1><p>We are targeting December 23 to retire GPT-5.6 Sol.</p></article></body></html>"""
PRESIDENT = """<html><head><title>總統出席動土典禮-總統府新聞-新聞與活動｜中華民國總統府</title>
<meta property="og:title" content="總統府新聞"><script type="application/ld+json">{"datePublished":"2017-02-26"}</script></head>
<body><p>中華民國115年12月11日</p><div class="article1"><p>賴清德總統今日上午出席智慧創新算力中心動土典禮。</p></div></body></html>"""


def document(url="https://www.anthropic.com/news/a", day=date(2026, 12, 18), body=("等待期是 14 天，期間不能做能力研究。",), **more):
    return sources.Document(url, more.get("publisher", "Anthropic"), more.get("kind", "official"), more.get("title", "公告"), day, list(body))


# ── 抓公告 ──────────────────────────────────────────────

def test_page_keeps_headings_as_context_and_drops_navigation():
    [doc] = sources.parse("https://www.anthropic.com/news/a", ANTHROPIC)
    assert doc.published == date(2026, 12, 18) and doc.title == "Expanding our safeguards"
    assert doc.paragraphs == ["# What we are doing", "We will block research on pretraining. We aren’t blocking all AI research."]


def test_one_page_with_many_dates_becomes_many_documents():
    new, old = sources.parse("https://help.openai.com/en/articles/1", NOTES)
    assert (new.published, old.published) == (date(2026, 12, 23), date(2026, 11, 23))
    assert new.url.endswith("#2026-12-23") and "doesn’t affect the API" in new.paragraphs[-1]


def test_wrong_metadata_date_is_ignored():
    """總統府頁面的 metadata 寫 2017 年，要看內文的民國日期。"""
    [doc] = sources.parse("https://www.president.gov.tw/News/1", PRESIDENT)
    assert doc.published == date(2026, 12, 11) and doc.title == "總統出席動土典禮"


def test_page_without_date_is_rejected():
    assert sources.parse("https://www.anthropic.com/news/a", ANTHROPIC.replace("article:published_time", "x")) == []


def test_page_with_the_other_layout_is_read_in_full():
    """DeepMind 有兩種版型。其中一種的 article 標籤只是「相關文章」小卡，真正的內文在別的地方。"""
    page = """<html><head><meta property="article:published_time" content="2026-12-21"><meta property="og:title" content="Real-time security oversight">
    </head><body><main><section><div class="rich-text"><p>Our tests cover 32,600 real sessions of AI agents.</p></div></section>
    <section><article><h3>Another story you may like</h3></article></section></main></body></html>"""
    [doc] = sources.parse("https://deepmind.google/blog/a", page)
    assert doc.paragraphs == ["Our tests cover 32,600 real sessions of AI agents."]


def test_newsletter_box_is_not_evidence():
    page = ANTHROPIC.replace("<p>Policy</p>", '<section class="@container/newsletter"><p>Product updates, guides, and more.</p></section>')
    [doc] = sources.parse("https://www.anthropic.com/news/a", page)
    assert not any("Product updates" in p for p in doc.paragraphs)


def test_only_listed_https_sites_are_read():
    for url in ("https://www.anthropic.com.evil.tw/news/a", "http://www.anthropic.com/news/a", "https://example.com"):
        with pytest.raises(ValueError, match="不在來源清單"):
            sources.download(url)


def test_one_failing_source_does_not_stop_others(tmp_path):
    book = Ledger(tmp_path / "l.duckdb")
    pages = {"https://www.anthropic.com/news/a": ANTHROPIC, "https://help.openai.com/en/articles/1": "<html></html>"}
    report = sources.collect(book, pages, read=pages.get)
    assert report["new"] == 1 and [u for u, _ in report["failed"]] == ["https://help.openai.com/en/articles/1"]


# ── 紀錄本。book 在 conftest.py：DuckDB 一定測，有設定 NEWS_TEST_POSTGRES 才加測 PostgreSQL ─────

def test_edited_page_keeps_every_version(book):
    first = document()
    edited = dataclasses.replace(first, paragraphs=["等待期改成 30 天，期間不能做能力研究。"])
    assert [book.keep(d, NOW) for d in (first, first, edited, first)] == [True, False, True, True]
    [latest] = book.documents()
    assert latest["version"] == 3 and "14 天" in latest["body"]


def test_future_announcement_is_invisible(book):
    book.keep(document(), NOW)
    assert book.documents(date(2026, 12, 17)) == [] and len(book.documents(date(2026, 12, 18))) == 1


def test_scoreboard_uses_last_decision_and_counts_false_support(book):
    rows = [dict(claim=str(i), verdict=v, support=.9, refute=.0, reason="") for i, v in enumerate(["支持", "支持", "矛盾"])]
    book.record(date(2026, 12, 26), "test", 1.0, rows)
    book.review(rows[0]["id"], "支持", seconds=4)
    book.review(rows[1]["id"], "支持", seconds=9)
    book.review(rows[1]["id"], "矛盾", "看錯了", seconds=6)       # 改變主意，以最後一次為準
    score = book.scoreboard()
    assert (score["reviewed"], score["agreed"], score["false_support"], score["false_support_rate"]) == (2, 1, 1, 1.0)
    assert score["seconds"] == 5 and not book.review("0" * 12, "支持")


def test_failed_write_leaves_nothing_behind(book):
    with pytest.raises(Exception):
        book.record(date(2026, 12, 26), "test", 1.0, [dict(claim="甲", verdict="大概吧", support=0, refute=0, reason="")])
    assert book.recent() == [] and book._rows("SELECT count(*) AS n FROM checks") == [{"n": 0}]


def test_input_is_data_not_sql(book):
    row = dict(claim="'); DROP TABLE verdicts; --", verdict="矛盾", support=0, refute=1, reason="")
    book.record(date(2026, 12, 26), "test", 1.0, [row])
    assert book.recent()[0]["claim"] == row["claim"]


def test_postgres_accepts_many_writers():
    """DuckDB 做不到這件事，這就是多人使用時換 PostgreSQL 的原因。"""
    if not (target := os.getenv("NEWS_TEST_POSTGRES")):
        pytest.skip("沒有設定 NEWS_TEST_POSTGRES")
    url = f"https://www.anthropic.com/race/{datetime.now().timestamp()}"
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: Ledger(target).keep(document(url, body=[f"第 {i} 次修改後的公告內容，用來測試同時寫入。"]), NOW), range(8)))
    rows = Ledger(target)._rows("SELECT version FROM documents WHERE url = ? ORDER BY version", (url,))
    assert [r["version"] for r in rows] == list(range(1, 9))


# ── 拆主張 ──────────────────────────────────────────────

def test_half_sentence_without_subject_is_not_split():
    for text in ("推薦系統這類非語言模型的開發，不在 Anthropic 的封鎖範圍內。", "GPT-5.6 退役後，所有人都無法再使用 Sol。"):
        [claim], _ = extract(text)
        assert claim.parts == (text.rstrip("。"),)


def test_opinion_question_and_guess_are_not_checked():
    claims, skipped = extract("等待期是 14 天。這也太誇張了吧。真的有必要嗎？恐怕明年會更嚴格。")
    assert [c.text for c in claims] == ["等待期是 14 天。"] and len(skipped) == 3


def test_every_exam_question_reaches_the_judge():
    """考試曾經直接把題目交給模型。221 題裡有 19 題在查證台會被跳過，成績卻看不出來。"""
    from evaluation.eval_claims import SPLITS, questions
    lost = [(r["claim"], s) for split in SPLITS for r in questions(split) for c, s in [extract(r["claim"], r["topic"])] if len(c) != 1 or s]
    assert lost == []


@pytest.mark.parametrize("text", ["OpenAI 執行長辭職。", "這項規定下個月生效。", "環保團體批評 OpenAI 低估了用水量。", "文化部：明年起補助 AI 創作。",
                                  "以太坊經歷了一次改版。", "網傳 OpenAI 要關閉台灣服務"])
def test_verifiable_sentence_is_never_skipped(text):
    """事實動詞列不完。只要不是問句、意見、猜測或署名，就要查。"""
    assert [len(x) for x in extract(text)] == [1, 0]


def test_bylines_and_captions_are_not_claims():
    claims, skipped = extract("記者王小明／台北報導\n以下是三大重點：\n▲OpenAI 總部（圖／路透）\n（圖／翻攝自 OpenAI 官網）\n延伸閱讀：OpenAI 推出新模型")
    assert claims == [] and len(skipped) == 5
    [claim], _ = extract("【記者王小明／台北報導】OpenAI 讓 GPT-5.6 Sol 退役。")
    assert claim.text == "OpenAI 讓 GPT-5.6 Sol 退役。"


def test_both_companies_needs_two_names():
    joint, _ = extract("兩家公司都會延後訓練。", "Anthropic 與 OpenAI 發表聯合聲明")
    alone, _ = extract("兩家公司都會延後訓練。", "Anthropic 發表聲明")
    assert joint[0].text == "Anthropic和OpenAI都會延後訓練。" and alone[0].text == "兩家公司都會延後訓練。"


def test_pronoun_is_replaced_by_last_named_subject():
    claims, _ = extract("Anthropic 宣布新的限制。該公司還把下一次訓練延後六週。")
    assert claims[1].text.startswith("Anthropic還把") and claims[1].original.startswith("該公司")


def test_two_facts_in_one_sentence_are_checked_separately():
    [claim], _ = extract("OpenAI 讓 GPT-5.6 Sol 從 ChatGPT 退役，API 也同步下架。")
    assert claim.parts == ("OpenAI 讓 GPT-5.6 Sol 從 ChatGPT 退役", "API 也同步下架")


# ── 數字 ────────────────────────────────────────────────

@pytest.mark.parametrize("claim, source, missing", [
    ("等待期 14 天", "a 14-day waiting period", []), ("等待期 30 天", "a 14-day waiting period", [30]),
    ("延後六週", "delayed by at least six weeks", []), ("12 月 23 日退役", "Retired on December 23, 2026", []),
    ("上下文 100 萬個 token", "a 1 million-token window", []), ("流失三成的客戶", "lost 30% of customers", []),
    ("培訓 50 萬名人才", "培訓至少五十萬名人才", []), ("GPT-5.5 退役", "We retired GPT-5.6", [5.5]),
    ("兩家公司都會延後", "Anthropic and OpenAI will delay", []), ("共有兩家醫院參加", "五家醫院參加", [2]), ("兩人受傷", "五人受傷", [2]),
    ("今年 6 月曾經發生", "In June we made a mistake", []), ("6 月發生", "It happened in July", [6]),
])
def test_numbers_match_across_languages(claim, source, missing):
    assert missing_numbers(claim, source) == missing


def test_release_day_counts_only_when_it_is_the_day_of_saying():
    day = date(2026, 12, 23)
    assert missing_numbers("OpenAI 12 月 23 日宣布退役", "We are retiring it.", day) == []
    assert missing_numbers("OpenAI 宣布 12 月 23 日退役", "We are retiring it.", day) == [12, 23]


@pytest.mark.parametrize("claim, day", [
    ("GPT-5.6 已經退役", date(2026, 12, 23)), ("GPT-5.6 在 7 月 9 日推出", date(2026, 7, 9)), ("2 月 30 日推出", date(2026, 12, 23)),
    ("2025 年 12 月 31 日推出", date(2025, 12, 31)), ("12 月 31 日之前退役", date(2026, 12, 31)),
])
def test_which_day_a_claim_is_about(claim, day):
    assert mentioned_date(claim, date(2026, 12, 23)) == day


def test_date_without_year_means_the_last_one():
    assert mentioned_date("11 月 5 日宣布", date(2026, 2, 1)) == date(2025, 11, 5)


@pytest.mark.parametrize("claim, source, missing", [
    ("GPT-7 明年推出", "We retired GPT-5.6", ["gpt7"]), ("GPT5.6 退役", "We retired GPT‑5.6", []),
    ("GPT 退役", "We retired GPT-5.6", []), ("Stability AI 創辦人批評", "Anthropic｜How Claude was used", ["stability"]),
])
def test_main_character_must_be_in_the_text(claim, source, missing):
    assert missing_names(claim, source) == missing


# ── 找原文與判定 ─────────────────────────────────────────

class FakeEmbedder:
    """向量只看幾個關鍵字，足夠測試流程。"""
    KEYS = ("等待期", "退役", "動土", "天")

    def encode(self, texts, prefix=""):
        v = np.array([[1e-3 + t.count(k) for k in self.KEYS] for t in texts], np.float32).reshape(len(texts), len(self.KEYS))
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class FakeModel:
    """依照（原文, 主張）是否含指定字詞給分，模擬模型的三種反應。"""
    settings = dict(support_at=.6, refute_at=.6, temperature=1.0, version="test")

    def __init__(self, rule):
        self.rule = rule

    def __call__(self, pairs):
        return np.array([self.rule(*p) for p in pairs], np.float32)


SAY = dict(yes=(.9, .08, .02), no=(.02, .08, .9), silent=(.05, .9, .05))


def library(*documents):
    rows = [dict(id=str(i), url=d.url, version=1, publisher=d.publisher, kind=d.kind, title=d.title, published=d.published,
                 first_seen=NOW, body="\n".join(d.paragraphs)) for i, d in enumerate(documents)]
    return EvidenceIndex(rows, FakeEmbedder())


def run(text, rule, *documents, day=date(2026, 12, 26), topic="", second=False):
    [claim], _ = extract(text, topic)
    index = library(*documents)
    hits = index.search(claim.text, day, 5, topic, about=claim.about)
    return Judge(FakeModel(rule), index.embedder if second else None)(claim, hits)               # second：要不要問第二意見


def test_search_tries_again_when_no_passage_mentions_the_subject():
    """中文的問句天生比較像中文公告，段落多的還會占滿名額。都沒提到主角時，只看提到它的公告再找一次。"""
    chips = document("https://www.nstc.gov.tw/a", body=[f"第{i}代設備已經退役，介面也同步下架，團隊說明後續的維護方式。" for i in range(6)], publisher="國科會")
    model = document("https://openai.com/index/b", body=["We retired GPT-5.6 Sol today. This change does not affect the API."], publisher="OpenAI")
    found = lambda text: {p.document["publisher"] for p, _ in library(chips, model).search(text, date(2026, 12, 26), 3)}
    assert found("GPT-5.6 Sol 已經退役，介面也同步下架。") == {"OpenAI"}
    assert found("GPT-7 已經退役，介面也同步下架。") == {"國科會"}                          # 沒有公告提到它，維持原本的結果


def test_no_announcement_before_that_day_means_unknown():
    result = run("等待期是 14 天。", lambda p, h: SAY["yes"], document(), day=date(2026, 12, 17))
    assert result.verdict == UNKNOWN and result.passage is None


def test_sentence_without_subject_only_looks_at_that_company():
    """「等待期是 30 天」接在 Anthropic 的稿子裡，不能拿 OpenAI 的 30 天來支持它。"""
    other = document("https://openai.com/index/b", body=["OpenAI 的等待期是 30 天，期間不能做能力研究。"], publisher="OpenAI")
    rule = lambda p, h: SAY["yes"] if "30 天" in p else SAY["no"]
    result = run("等待期是 30 天。", rule, document(), other, topic="Anthropic 內部試行訓練等待期")
    assert result.verdict == REFUTED and result.passage.document["publisher"] == "Anthropic"
    assert run("OpenAI 的等待期是 30 天。", rule, document(), other, topic="Anthropic 內部試行").verdict == SUPPORTED
    [claim], _ = extract("第一代晶片已經下線。", "台大團隊開發晶片")
    assert "臺灣大學" in claim.about                                                     # 公告裡寫的是全名


def test_subject_we_never_collected_is_not_compared_with_strangers():
    """隨手打一家沒收錄的公司「聯合報推出 AI 搜尋」，系統拿 OpenAI 的公告來比，還說官方原文和它相反。"""
    wrong = lambda p, h: SAY["no"]                                                       # 模型常把不相干的原文看成矛盾
    result = run("聯合報推出 AI 搜尋。", wrong, document())
    assert result.verdict == UNKNOWN and result.passage and "補上名稱" in result.reason        # 最接近的一段照樣附上，只是不下結論
    assert run("等待期間不能做能力研究。", wrong, document()).verdict == REFUTED              # 沒寫是誰，但公告正好在談這件事
    assert run("這項規定下個月生效。", wrong, document(), topic="等待期是 14 天").verdict == REFUTED          # 標題對得上也算
    assert run("這項規定下個月生效。", wrong, document(), topic="Anthropic 的新規定").verdict == REFUTED     # 標題說了是誰


def test_not_mentioned_is_not_the_same_as_denied(monkeypatch):
    """公告只是沒提「台灣辦公室動土」，模型卻說和原文相反。要說矛盾之前，先問這兩段話是不是在談同一件事。"""
    small = dict(weight=[0] * len(FakeEmbedder.KEYS) + [1], bias=0, at=.5)                # 假的第二意見：兩段話夠像，才算在談同一件事
    monkeypatch.setattr(FakeModel, "second", small, raising=False)

    def ask(text, say):
        return run(text, lambda p, h: SAY[say], document(), second=True)

    other = ask("Anthropic 台灣辦公室動土。", "no")
    assert other.verdict == UNKNOWN and "談的好像是別的事" in other.reason and other.passage           # 最接近的一段照樣附上，給記者看
    assert ask("Anthropic 的等待期是 30 天。", "no").verdict == REFUTED                    # 真的在談同一件事，照樣說矛盾
    assert ask("Anthropic 台灣辦公室動土。", "yes").verdict == SUPPORTED                   # 只管矛盾，不插手支持
    monkeypatch.setattr(FakeModel, "second", None)
    assert ask("Anthropic 台灣辦公室動土。", "no").verdict == REFUTED                     # 舊版本沒有這個檔案，照原本的規則走


def test_second_opinion_never_turns_a_denial_into_support(monkeypatch):
    """「OpenAI 搬到東京」：公告在談多倫多的新辦公室。模型覺得一段相反、一段支持，相反的被否決後，竟然改口說「支持」。"""
    monkeypatch.setattr(FakeModel, "second", dict(weight=[0] * len(FakeEmbedder.KEYS) + [1], bias=0, at=2), raising=False)     # 永遠說「不是同一件事」
    office = [document(f"https://openai.com/index/{i}", body=[text], publisher="OpenAI") for i, text in enumerate((
        "OpenAI 宣布多倫多的新辦公室今天動土，預計明年落成。", "OpenAI 會在新的城市增聘員工，擴大當地的研究團隊。"))]
    whole = lambda p, h: SAY["no"] if "動土" in p else (.8, .1, .1)
    assert run("OpenAI 的東京總部動土。", whole, *office).verdict == REFUTED
    assert run("OpenAI 的東京總部動土。", whole, *office, second=True).verdict == UNKNOWN
    half = lambda p, h: SAY["no"] if h.startswith("API") else (.8, .1, .1)                              # 整句像支持，後半句相反
    text = "OpenAI 的東京總部動土，API 也同步下架。"
    assert run(text, half, *office).verdict == REFUTED and run(text, half, *office, second=True).verdict == UNKNOWN


def test_media_report_is_never_official_evidence():
    assert run("等待期是 14 天。", lambda p, h: SAY["yes"], document(kind="media")).verdict == UNKNOWN


def test_model_says_yes_but_number_is_absent():
    """模型被騙了，數字規則要擋下來。"""
    result = run("等待期是 30 天。", lambda p, h: SAY["yes"], document())
    assert result.verdict == UNKNOWN and "30" in result.reason


def test_text_about_someone_else_cannot_refute():
    result = run("GPT-7 等待期是 14 天。", lambda p, h: SAY["no"], document())
    assert result.verdict == UNKNOWN and result.refute == pytest.approx(.9)


def test_less_relevant_passage_cannot_outvote_the_best_one():
    """最相關的公告說了同一件事，不相干的公告被模型誤認為矛盾。"""
    rule = lambda p, h: SAY["yes"] if "14 天" in p else SAY["no"]
    result = run("等待期是 14 天。", rule, document(), document("https://www.president.gov.tw/News/2", body=["總統今天出席沙崙算力中心的動土典禮。"]))
    assert result.verdict == SUPPORTED and "14 天" in result.passage.text


def test_old_announcement_cannot_refute_newer_news():
    """七月上市、十二月退役。舊公告和新消息說法不同，不代表新消息是錯的。"""
    old = document("https://openai.com/index/a", date(2026, 7, 9), ["GPT-5.6 Sol 今天開始在 ChatGPT 提供給付費使用者，退役日期未定。"])
    new = document("https://openai.com/index/b", date(2026, 12, 23), ["GPT-5.6 Sol 今天從 ChatGPT 退役，付費使用者改用新模型。"])
    rule = lambda p, h: SAY["yes"] if "今天從" in p else SAY["no"]
    result = run("GPT-5.6 Sol 已經從 ChatGPT 退役。", rule, old, new)
    assert result.verdict == SUPPORTED and "今天從" in result.passage.text and "今天開始" in result.more[0].text


def test_exam_follows_the_settings_reporters_get(monkeypatch):
    """考試程式曾經自己抄了一份設定。正式規則改了，成績卻一動也不動，等於沒有考。"""
    from evaluation.eval_claims import answer
    from newsbrief.check import FactDesk
    old = document("https://openai.com/index/a", date(2026, 7, 9), ["GPT-5.6 Sol 今天開始在 ChatGPT 提供給付費使用者，退役日期未定。"])
    new = document("https://openai.com/index/b", date(2026, 12, 23), ["GPT-5.6 Sol 今天從 ChatGPT 退役，付費使用者改用新模型。"])
    model = FakeModel(lambda p, h: (.8, .1, .1) if "今天從" in p else SAY["no"])
    exam = lambda: answer([dict(claim="GPT-5.6 Sol 已經從 ChatGPT 退役。", topic="")], library(old, new), model)[0]
    assert exam().verdict == SUPPORTED
    monkeypatch.setattr(Judge, "FADE", 0)
    monkeypatch.setattr(Judge, "HALF_LIFE", 1e9)                                         # 不管相關程度和時間，舊公告就會來反駁
    assert exam().verdict == REFUTED and len(exam().more) == 1
    monkeypatch.setattr(FactDesk, "CANDIDATES", 1)
    assert exam().more == ()                                                             # 只給一段，就沒有其他段落可看


def test_reporter_is_warned_only_when_the_other_passage_matters():
    """同一天的另一份公告說法相反要提醒；十年前的舊公告不用。"""
    rule = lambda p, h: SAY["yes"] if "14 天" in p else (.05, .15, .8)
    other = ["等待期改成 30 天，期間不能做能力研究。"]
    near = run("等待期是 14 天。", rule, document(), document("https://www.anthropic.com/news/b", body=other))
    old = run("等待期是 14 天。", rule, document(), document("https://www.anthropic.com/news/b", date(2016, 12, 18), other))
    assert near.verdict == old.verdict == SUPPORTED and "一起看" in near.reason and "一起看" not in old.reason


def test_unsure_model_answers_unknown():
    assert run("等待期是 14 天。", lambda p, h: (.55, .4, .05), document()).verdict == UNKNOWN


def test_weak_contradiction_is_reported_as_uncertain(monkeypatch):
    """矛盾的門檻放得比較低，才抓得到更多錯。把握不高時，理由要老實說。"""
    monkeypatch.setattr(FakeModel, "settings", FakeModel.settings | dict(support_at=.7, refute_at=.4))
    weak, strong = (run("等待期是 14 天。", lambda p, h: (.1, .9 - no, no), document()) for no in (.5, .8))
    assert weak.verdict == strong.verdict == REFUTED and "把握不高" in weak.reason and "把握不高" not in strong.reason


def test_half_wrong_sentence_is_not_supported():
    """整句看起來像對的，但後半句和原文相反。"""
    rule = lambda p, h: SAY["no"] if h.startswith("API") else SAY["yes"]
    result = run("GPT-5.6 Sol 從 ChatGPT 退役，API 也同步下架。", rule, document(body=["We retired GPT-5.6 Sol in ChatGPT 退役. The API is unchanged."]))
    assert result.verdict == REFUTED and "API 也同步下架" in result.reason


def test_supported_claim_points_to_original_text():
    result = run("等待期是 14 天。", lambda p, h: SAY["yes"], document(), document("https://openai.com/index/b", body=["沙崙算力中心今天正式舉行動土典禮。"]))
    assert result.verdict == SUPPORTED and "14 天" in result.passage.text


def test_very_long_sentence_is_narrowed_to_the_clause_that_matters():
    """中文公告常常一句寫兩百字，整句都塗黃等於沒標。"""
    from types import SimpleNamespace
    from newsbrief.check import LONG, FactDesk
    text = "因應人工智慧快速發展，" + "以及各界對運算資源的需求日益增加，" * 6 + "中心預計於2029年啟用，請各單位配合。"
    row = dict(id="1", url="u", version=1, publisher="國科會", kind="official", title="動土", published=date(2026, 12, 11), first_seen=NOW, body=text)
    result = SimpleNamespace(passage=split(row)[0], verdict=SUPPORTED, about="中心 2029 年啟用。")
    desk = FactDesk.__new__(FactDesk)
    desk.judge = Judge(FakeModel(lambda p, h: SAY["yes"] if "2029" in p else SAY["silent"]))
    assert len(text) > LONG and desk._quote(result) == "中心預計於2029年啟用，"


def test_long_paragraph_is_split_without_losing_sentences():
    text = "".join(f"這是第{i}句，說明公告裡的第{i}個重點以及它的影響範圍。" for i in range(40))
    row = dict(id="1", url="u", version=1, publisher="國科會", kind="official", title="t", published=date(2026, 1, 1), first_seen=NOW, body=text)
    joined = "".join(p.text for p in split(row))
    assert len(split(row)) > 1 and all(f"第{i}句" in joined for i in range(40))


# ── 第二意見的教材與版本 ──────────────────────────────────

@pytest.mark.parametrize("text, wrong", [
    ("等待期是 14 天。", "天"), ("這項變動不會影響 API。", "這項變動會影響 API。"), ("使用者可以在 ChatGPT 使用新模型。", "使用者不能在 ChatGPT 使用新模型。"),
    ("GPT-5.6 是目前的模型。", ""), ("這次機會讓團隊受惠。", ""),                              # 型號不是數量；「機會」的會不能換。改不了就不出題
])
def test_lessons_really_say_the_opposite(text, wrong):
    import random
    from evaluation.second_opinion import opposite
    made = opposite(text, random.Random(1))
    assert (made.endswith("天。") and made != text and missing_numbers(made, text)) if wrong == "天" else made == wrong


def test_lesson_with_two_companies_is_not_rewritten():
    """主角換成別家，原文才會真的沒談過。句子裡有兩家時，只換一家可能還是對的。"""
    import random
    from evaluation.second_opinion import someone_else
    assert "OpenAI" not in someone_else("OpenAI 推出新模型。", random.Random(1)) and someone_else("OpenAI 和 Google 合作。", random.Random(1)) == ""


def test_every_file_the_model_uses_is_part_of_its_name(tmp_path):
    """第二意見換了、版本名稱卻沒變，紀錄本就分不出一筆判定是誰做的。"""
    from evaluation.export_claims import version_of
    (tmp_path / "model.onnx").write_text("主模型")
    names = [version_of(tmp_path)]
    for text in ("第一版", "第二版"):
        (tmp_path / "second.json").write_text(text)
        names.append(version_of(tmp_path))
    assert len(set(names)) == 3


# ── 網頁服務 ─────────────────────────────────────────────

@pytest.fixture
def client(tmp_path, monkeypatch):
    """整條流程走一次：假的模型，真的紀錄本和真的 API。"""
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from newsbrief import api
    from newsbrief.check import FactDesk
    book = Ledger(tmp_path / "ledger.duckdb")
    book.keep(document(), NOW)
    book.keep(document("https://www.ithome.com.tw/news/1", kind="media", publisher="iThome", body=["媒體報導指出等待期可能會延長。"]), NOW)
    rule = lambda p, h: SAY["yes"] if "14 天" in p and "14" in h else SAY["silent"]
    monkeypatch.setattr(api, "NewsBrief", lambda **kwargs: SimpleNamespace(retriever=SimpleNamespace(articles=SimpleNamespace(date=np.array(["2026-05-06"])))))
    monkeypatch.setattr(api, "Ledger", lambda: book)
    monkeypatch.setattr(api, "open_fact_desk", lambda: FactDesk(book, FakeEmbedder(), FakeModel(rule)))
    monkeypatch.setattr(api, "LOG", tmp_path / "desk.duckdb")
    monkeypatch.setattr(api, "RUNTIME", tmp_path)
    monkeypatch.delenv("NEWS_AUTO_FEEDS", raising=False)
    with TestClient(api.app) as c:
        yield c


def test_check_then_review_updates_the_scoreboard(client):
    report = client.post("/check", json={"text": "等待期是 14 天。等待期會延長到明年。", "as_of": "2026-12-26"}).json()
    yes, unknown = report["claims"]
    assert yes["verdict"] == SUPPORTED and yes["evidence"]["quote"] == "等待期是 14 天，期間不能做能力研究。" and yes["media"] is None
    assert unknown["verdict"] == UNKNOWN and unknown["media"]["publisher"] == "iThome"        # 官方沒說，媒體有報
    assert unknown["evidence"]["text"] and unknown["evidence"]["quote"] == ""                 # 最接近的一段可以看，但不能標成證據
    assert client.get("/scoreboard").json()["false_support_rate"] is None
    for decision in ("證據不足", "矛盾"):                                                    # 改過主意，只算最後一次
        assert client.post("/review", json={"verdict_id": yes["id"], "decision": decision, "seconds": 12}).status_code == 200
    board = client.get("/scoreboard").json()
    assert (board["reviewed"], board["agreed"], board["false_support"]) == (1, 0, 1)


def test_same_image_can_serve_vertex_ai(client):
    """Vertex AI 送來 instances，要照順序回傳一樣多的 predictions。"""
    reply = client.post("/predict", json={"instances": [{"text": "等待期是 14 天。"}, {"text": "等待期會延長到明年。"}], "parameters": {}})
    assert [p["claims"][0]["verdict"] for p in reply.json()["predictions"]] == [SUPPORTED, UNKNOWN]
    assert client.post("/predict", json={"instances": []}).status_code == 422


def test_bad_input_is_refused(client):
    assert client.post("/check", json={"text": "   "}).status_code == 422
    assert client.post("/check", json={"text": "字" * 3001}).status_code == 422
    assert client.post("/review", json={"verdict_id": "0" * 12, "decision": "支持"}).status_code == 404
    assert client.post("/review", json={"verdict_id": "0" * 12, "decision": "真的"}).status_code == 422


def test_future_announcement_is_invisible(client):
    [row] = client.post("/check", json={"text": "等待期是 14 天。", "as_of": "2026-12-17"}).json()["claims"]
    assert row["verdict"] == UNKNOWN and row["evidence"] is None


def test_documents_list_has_no_full_text(client):
    rows = client.get("/documents").json()
    assert len(rows) == 2 and all("body" not in r for r in rows)


def test_new_announcement_never_makes_the_reporter_wait(tmp_path):
    """第一次部署到叢集時，剛收進 66 份公告，第一位記者等了 52 秒。向量要在背景算，不能在按下按鈕之後才算。"""
    from newsbrief.check import FactDesk

    class Counting(FakeEmbedder):
        passages = 0

        def encode(self, texts, prefix="passage: "):
            self.passages += len(texts) if prefix == "passage: " else 0
            return super().encode(texts, prefix)

    book, embedder = Ledger(tmp_path / "ledger.duckdb"), Counting()
    desk = FactDesk(book, embedder, FakeModel(lambda p, h: SAY["yes"]))
    book.keep(document(), NOW)
    before = desk.run("等待期是 14 天。", as_of=date(2026, 12, 26))
    assert (before["documents"], embedder.passages) == (0, 0)                # 先用手上的索引，不停下來重建
    desk.refresh()                                                           # 網頁服務在背景每分鐘做這件事
    after = desk.run("等待期是 14 天。", as_of=date(2026, 12, 26))
    assert after["documents"] == 1 and after["claims"][0]["verdict"] == SUPPORTED
    book.keep(document("https://openai.com/index/b", publisher="OpenAI"), NOW)
    desk.checked -= desk.TRUST + 1                                           # 背景工作停擺超過十分鐘：寧可等，也不用過期的公告
    assert desk.run("等待期是 14 天。", as_of=date(2026, 12, 26))["documents"] == 2


def test_background_work_tries_again_after_a_failure():
    """資料庫斷線一次，背景工作不能就此停擺。"""
    from threading import Event
    from newsbrief import api
    tried, stop = [], Event()

    def work():
        tried.append(1)
        if len(tried) == 1:
            raise OSError("資料庫斷線")
        stop.set()

    api.repeat(work, .01, stop)
    assert len(tried) == 2


def test_second_server_reuses_the_vectors(book, monkeypatch):
    """第一台算過的段落，第二台開機就有。換了模型不能混用。"""
    from newsbrief.evidence import MultilingualEmbedder
    computed = []
    monkeypatch.setattr(MultilingualEmbedder, "_encode", lambda self, texts, prefix: computed.extend(texts) or np.eye(3, dtype=np.float32)[[len(t) % 3 for t in texts]])

    def start(version):
        embedder = MultilingualEmbedder.__new__(MultilingualEmbedder)
        embedder.remember(book, version)
        return embedder

    first = start("模型一").encode(["甲", "乙乙", "甲"])
    assert computed == ["甲", "乙乙"]                                      # 同一段只算一次
    np.testing.assert_array_equal(start("模型一").encode(["甲", "乙乙", "甲"]), first)
    assert computed == ["甲", "乙乙"]                                      # 第二台沒有重算
    start("模型一").encode(["甲", "丙丙丙"])
    assert computed == ["甲", "乙乙", "丙丙丙"]                             # 只算新的
    start("模型二").encode(["甲"])
    assert computed[-1] == "甲"
    book.keep_vectors("模型一", {k: b"x" for k in book.vectors("模型一")})    # 重複存不會報錯，也不會蓋掉
    assert b"x" not in book.vectors("模型一").values()


def test_vectors_keep_their_order_and_bad_numbers_are_refused():
    """同一批會照長度重排，算完要放回原位。算出無效數字時要停下來，不能悄悄拿去搜尋。"""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from newsbrief.evidence import MultilingualEmbedder

    class Tokenizer:
        pad_token_id = 0

        def __call__(self, texts, **kwargs):
            return {"input_ids": [[ord(c) % 97 + 1 for c in t] for t in texts]}

    class Model:
        config, broken = SimpleNamespace(hidden_size=4), False

        def __call__(self, input_ids, attention_mask):
            hidden = torch.nn.functional.one_hot(input_ids % 4, 4).float()
            return SimpleNamespace(last_hidden_state=hidden * float("nan") if self.broken else hidden)

    embedder = MultilingualEmbedder.__new__(MultilingualEmbedder)
    embedder.torch, embedder.device, embedder.tok, embedder.model = torch, "cpu", Tokenizer(), Model()
    texts = ["比較長的一段文字" * 5, "短句", "中等長度的文字"] * 20
    together = embedder._encode(texts, "")
    np.testing.assert_allclose(together, np.concatenate([embedder._encode([t], "") for t in texts]), atol=1e-6)
    embedder.model.broken = True
    with pytest.raises(ValueError, match="無效"):
        embedder._encode(texts, "")
