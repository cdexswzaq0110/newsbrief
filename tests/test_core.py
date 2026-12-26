"""不需要模型和資料就能跑的單元測試：python -m pytest -q"""
import numpy as np
import pytest

from newsbrief.generate import parse_points, split_sentences
from newsbrief.prepare import VARIANT, parse_page, pick_taiwan, to_desks
from newsbrief.retrieve import BM25, rank, tokenize, top_k
from newsbrief.verify import Verifier, chinese_to_int, coverage, numbers


@pytest.mark.parametrize("text, value", [("八", 8), ("十五", 15), ("二十", 20), ("四百三十", 430), ("兩千零五", 2005),
                                         ("二〇二一", 2021), ("三萬五千", 35000), ("一億二千萬", 120_000_000), ("三萬億", 3 * 10**12)])
def test_chinese_to_int(text, value):
    assert chinese_to_int(text) == value


def test_numbers_unify_formats():
    assert numbers("造成八人死亡、1,200戶停電") == {8, 1200}
    assert numbers("1.2萬人") == {12000}
    assert numbers("一名男子") == set()            # 量詞用法的「一」不算數字
    assert numbers("第十四屆運動會") == set()      # 序數不拆開
    assert numbers("數十年來") == set()
    assert 15 in numbers("瘦了十五磅", loose=True)


class FakeEmbedder:
    def encode(self, texts):
        return np.ones((len(texts), 1), np.float32)  # 相似度固定為 1，只測規則


def test_verifier_rejects_changed_number_and_picks_source():
    v = Verifier(FakeEmbedder())
    sources = ["2009年8月17日花蓮外海發生規模6.5地震。", "化工廠爆炸造成3人受傷。"]
    j, verdict = v.attribute(["化工廠爆炸，3人受傷。"], sources)[0]
    assert j == 1 and verdict.ok
    _, verdict = v.attribute(["化工廠爆炸，5人受傷。"], sources)[0]
    assert not verdict.ok and "5" in verdict.reason


def test_verifier_known_gap_opposite_meaning():
    """已知弱點：語意相反但用字相近時，目前抓不到。補強後這個測試要跟著改。"""
    verdict = Verifier(FakeEmbedder()).check_many([("立法院否決這項法案。", "立法院通過這項法案。")])[0]
    assert verdict.ok


def test_tokenize_and_coverage():
    assert tokenize("花蓮地震 GPT 4.5") == ["gpt", "4.5", "花蓮", "蓮地", "地震"]
    assert coverage("花蓮地震", "花蓮地震") == 1
    assert coverage("花蓮地震", "股市上漲") == 0


def test_bm25_prefers_matching_document():
    s = BM25(["花蓮發生地震", "股市收盤上漲", "台北捷運通車"]).scores("花蓮地震")
    assert s.argmax() == 0 and s[1] == 0


def test_rank_and_top_k_agree():
    s = np.array([0.1, 0.9, 0.5, 0.7])
    assert rank(s).tolist() == [4, 1, 3, 2]
    assert top_k(s, 2).tolist() == [1, 3]
    assert top_k(s, 10).tolist() == [1, 3, 2, 0]


def test_parse_points():
    text = "- 甲地在2015年發生火災。[2]\n**小標題**\n- 乙地在2016年發生火災 [9]。\n- 甲地在2015年發生火災。[2]"
    assert parse_points(text, 3) == [("甲地在2015年發生火災。", 1), ("乙地在2016年發生火災。", None)]


def test_split_sentences_keeps_closing_quote():
    assert split_sentences("市長今天在記者會上說：「我們會盡全力救災。」隨後離開現場前往醫院探視傷者。")[0].endswith("」")


def test_parse_page_removes_answers_from_body():
    raw = ("{{date|2020年1月2日}}\n" + "這是一則用來測試的新聞內文，" * 8 + "\n== 相關新聞 ==\n* [[另一篇報導]]\n[[Category:政治]]")
    title, day, body, tags, related = parse_page(("測試標題", None, raw))
    assert day == "2020-01-02" and tags == ["政治"] and related == ["另一篇報導"]
    assert "另一篇報導" not in body  # 答案不可以留在內文


def test_to_desks_uses_keywords():
    assert to_desks(["香港嘉禾大廈五級火警", "香港"]) == ["災難事故"]
    assert to_desks(["亞洲"]) == []


def test_pick_taiwan_variant():
    assert VARIANT.sub(pick_taiwan, "使用-{zh-cn:网络;zh-tw:網路}-投票") == "使用網路投票"
