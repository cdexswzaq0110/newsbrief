"""查證第四步：看著原文，判斷它支持這句主張、和它矛盾，還是根本沒說。

模型只負責「讀」，給出三個機率。怎麼下結論由七條規則決定，都是在開發組看過錯題後加的：
1. 數字和主角要在場。原文沒寫 30 天，就不能說它支持 30 天；沒提到 GPT-7，就不能拿來反對 GPT-7 的消息。
2. 越相關的段落，說話份量越重。模型常把不相干的段落看成矛盾。
3. 離稿子說的時間越近，份量越重。產品七月上市、十二月退役，不能拿七月的公告反駁十二月的消息。
4. 一句話講兩件事時逐件檢查。有一半和原文相反，而且把握更高，整句就是矛盾。
5. 把握不夠就回答「證據不足」。寧可請記者自己看，也不亂說「有根據」。
6. 看不出在說誰，讀到的原文也沒談過類似的事，就不要硬比。「聯合報推出 AI 搜尋」不能拿 OpenAI 的公告來反駁。
7. 要說矛盾之前，再問一個很小的模型：這兩段話真的在談同一件事嗎？公告只是沒提「OpenAI 執行長辭職」，不等於否認。
   它只能把「矛盾」降成「證據不足」，不能讓答案變成「支持」。

這裡判斷的是「原文和主張的關係」，不是主張的真假。原文自己也可能寫錯。
"""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .config import CLAIM_MODEL
from .facts import digits, mentioned_date, missing_names, missing_numbers
from .retrieve import tokenize

SUPPORTED, UNKNOWN, REFUTED = VERDICTS = ("支持", "證據不足", "矛盾")
COMPARE = re.compile(r"超過|不到|至少|最多|最少|將近|接近|大約|約|逾|低於|高於|多達|以上|以下|以內|左右|多[萬億名人個]")


def shared(text, source):
    """text 的字詞（中文取相鄰兩字，英文和數字取整個詞）有幾成出現在原文裡。"""
    words = set(tokenize(digits(text)))
    return len(words & set(tokenize(digits(source)))) / max(len(words), 1)


@dataclass
class Judgement:
    verdict: str
    support: float        # 最支持的那一段有多支持
    refute: float         # 最矛盾的那一段有多矛盾
    reason: str
    passage: object = None
    about: str = ""       # 判的是整句，還是其中一半
    more: tuple = ()      # 其他也該看一眼的段落，照份量排


class ClaimModel:
    """微調過的 mDeBERTa。輸入（原文段落, 主張），輸出三個機率。

    只用 CPU 也要快，靠三件事，而且答案和一般做法一個位數都不差：
    1. 一次讀一對，不和別的湊成一批。湊成一批時，短的要補空白到和最長的一樣，補的空白也要算。
    2. 每個核心各讀一對，不要全部核心擠著讀同一對。
    3. 讀過的記起來。記者改一句再查一次，其他句子直接用上次的分數。
    """

    def __init__(self, folder=CLAIM_MODEL, threads=None):
        from tokenizers import Tokenizer
        import onnxruntime as ort
        self.settings = json.loads((folder / "decision.json").read_text(encoding="utf8"))
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.enable_truncation(320, strategy="only_first")   # 太長只截原文，主張一定完整
        self.tok.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])
        self.pool = ThreadPoolExecutor(threads or int(os.getenv("NEWS_THREADS") or max(1, os.cpu_count() // 2)))
        self.read = lru_cache(maxsize=10_000)(self._read)
        small = folder / "second.json"                           # 規則 7 用的小模型，和主模型一起訓練、一起換版
        self.second = json.loads(small.read_text(encoding="utf8")) if small.exists() else None

    def _read(self, pair):
        enc = self.tok.encode(*pair)
        logits = self.session.run(["logits"], {"input_ids": np.array([enc.ids], np.int64),
                                               "attention_mask": np.array([enc.attention_mask], np.int64)})[0][0]
        scaled = logits / self.settings["temperature"]           # 溫度校準：讓 0.8 真的代表大約八成把握
        exp = np.exp(scaled - scaled.max())
        return exp / exp.sum()

    def __call__(self, pairs):
        return np.array(list(self.pool.map(self.read, pairs)), np.float32).reshape(-1, 3)


class SecondOpinion:
    """第二意見：這兩段話在談同一件事嗎？只在主模型要說「矛盾」時才問。

    主模型的教材裡，兩段話一定在談同一件事，所以它分不出「說法相反」和「根本沒提」。這裡只有一層邏輯迴歸，
    把兩個向量逐格相乘，每一格乘上各自的權重再加總。原文的向量搜尋時已經算好，幾乎不花時間。
    怎麼訓練、門檻怎麼訂，見 evaluation/second_opinion.py。
    """

    def __init__(self, small, embedder):
        self.weight, self.bias, self.at, self.embedder = np.array(small["weight"]), small["bias"], small["at"], embedder

    def __call__(self, text, passage):
        a, b = self.embedder.encode([text], "query: ")[0], self.embedder.encode([passage.context])[0]
        return float(np.append(a * b, a @ b) @ self.weight + self.bias) >= self.at


class Judge:
    FADE = 2              # 相關程度的份量 =（相關分數 ÷ 最高分）的平方
    HALF_LIFE = 90        # 公告日期和稿子說的時間每差 90 天，份量減半
    RELATED = 0.5         # 看不出在說誰時，句子或標題要有一半的字詞出現在同一段原文，才拿來比

    def __init__(self, model, embedder=None):
        self.model = model
        small = getattr(model, "second", None)
        self.same_matter = SecondOpinion(small, embedder) if small and embedder else lambda text, passage: True
        self.support_at = model.settings["support_at"]
        self.refute_at = model.settings["refute_at"]

    def __call__(self, claim, hits):
        """claim 是 claims.Claim；hits 是檢索結果 [(段落, 相關分數)]，最相關的在最前面。"""
        if not hits:
            return Judgement(UNKNOWN, 0.0, 0.0, "指定日期以前，沒有收錄到相關的官方公告")
        passages, relevance = zip(*hits)
        if claim.about is None and max(shared(t, p.text) for t in (claim.text, claim.topic) for p in passages) < self.RELATED:
            return Judgement(UNKNOWN, 0.0, 0.0, "收錄的公告好像沒談過這件事。如果句子省略了是誰，請補上名稱或稿件標題再查一次", passages[0])
        published = [p.document["published"] for p in passages]
        said = mentioned_date(claim.text, max(published))
        apart = np.array([abs((day - said).days) for day in published])
        close = (np.array(relevance) / max(relevance)) ** self.FADE
        fresh = 0.5 ** (apart / self.HALF_LIFE)
        weight = close * fresh
        whole, sure = self._decide(claim.text, passages, weight)
        if whole.verdict == REFUTED:
            if self.same_matter(claim.text, whole.passage):       # 整句已經和原文相反，就不用再逐件檢查
                return whole
            whole, sure = self._doubt(whole), 0.0
        for text in claim.parts if len(claim.parts) > 1 else ():
            part, against = self._decide(text, passages, weight)
            if part.verdict == REFUTED and against >= sure:
                if self.same_matter(text, part.passage):
                    part.reason = f"其中「{text}」和原文相反"
                    return part
                whole = self._doubt(part)                         # 有一半可能有問題，整句就不能說支持
        return whole

    @staticmethod
    def _doubt(answer):
        """第二意見認為談的是別的事。只降成「證據不足」：曾經把多倫多當成東京，矛盾被否決後變成了「支持」。"""
        return replace(answer, verdict=UNKNOWN, reason="最接近的公告談的好像是別的事，沒有直接說到這一句")

    def _decide(self, text, passages, weight):
        """回傳（判定, 把握）。把握是模型的機率乘上段落份量，用來比較哪一邊的證據比較強。"""
        scores = self.model([(p.context, text) for p in passages])
        lack = [missing_names(text, p.context) for p in passages]
        absent = [[] if COMPARE.search(text) else missing_numbers(text, p.context, p.document["published"]) for p in passages]
        named = np.array([not x for x in lack])
        complete = named & np.array([not x for x in absent])
        yes, no = scores[:, 0] * weight, scores[:, 2] * weight
        near = int(yes.argmax())                      # 最支持的那段，不管數字對不對
        s = int((yes * complete).argmax())            # 最支持，而且名字和數字都齊全
        r = int((no * named).argmax())                # 最矛盾，而且主角有到場
        support, refute = float(scores[near, 0]), float(scores[r, 2])

        def result(verdict, best, reason, column, sure=0.0):
            order = np.argsort(-(scores[:, column] * weight), kind="stable")
            more = tuple(passages[i] for i in order if i != best)[:2]
            return Judgement(verdict, support, refute, reason, passages[best], text, more), sure

        agree = complete[s] and scores[s, 0] >= self.support_at
        against = named[r] and refute >= self.refute_at
        if agree and (not against or yes[s] >= no[r]):
            also = "；另一段的說法不同，請一起看" if no[r] >= self.refute_at else ""      # 份量夠重才提醒
            support = float(scores[s, 0])
            return result(SUPPORTED, s, "原文說了同一件事" + also, 0, float(yes[s]))
        if against:
            clear = refute >= self.support_at      # 門檻低是為了多抓錯，所以把握不高時要明講
            return result(REFUTED, r, "原文的說法和這句話相反" if clear else "原文的說法可能和這句話相反，但把握不高", 2, float(no[r]))
        if support >= self.support_at:
            gap = "沒有提到：" + "、".join(lack[near]) if lack[near] else "沒有這個數字：" + "、".join(f"{n:g}" for n in absent[near])
            return result(UNKNOWN, near, "意思相近，但原文" + gap, 0)
        best, column = (near, 0) if yes[near] >= no[r] else (r, 2)
        return result(UNKNOWN, best, "找到相關公告，但沒有明確說到這件事", column)
