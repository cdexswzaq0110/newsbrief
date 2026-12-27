"""查證第二步：把記者貼上的一段文字，拆成一句一句可以查證的主張。

「這項政策太誇張了」是意見，查不了；「等待期是 14 天」有對錯，查得了。
每一句沒被採用的話都附上原因，記者才知道系統漏看了什麼。
"""
import re
from dataclasses import dataclass

from .facts import PLAIN, digits, names as english_names
from .verify import numbers

# 句子要先補上主詞才能單獨查。「該公司還延後訓練」拆出來單看，不知道是誰延後
PRONOUN = re.compile(r"^(?:而|但|不過|此外|另外|同時|並且)?[，]?(該公司|該機構|該校|他們|它們|她們|它|對方|官方|兩家公司|雙方)")
NAME = re.compile(r"Anthropic|OpenAI|Google DeepMind|Google|DeepMind|Meta|微軟|Microsoft|蘋果|Apple|輝達|NVIDIA|"
                  r"總統府|行政院|國科會|數發部|數位發展部|經濟部|國發會|國網中心|台積電|賴清德|MIT|臺大|台大|北科大")
# 同一個機構的不同寫法。稿子寫「台大」，公告寫的是「國立臺灣大學」
SAME = (("微軟", "Microsoft"), ("蘋果", "Apple"), ("輝達", "NVIDIA"), ("台大", "臺大", "臺灣大學"), ("北科大", "臺北科技大學"),
        ("數發部", "數位發展部"), ("國網中心", "國家高速網路與計算中心"), ("國發會", "國家發展委員會"), ("國科會", "國家科學及技術委員會"))
# 稿子裡不是在說一件事的行：署名、圖說、過場。開頭的網址、標籤和【記者○○／台北報導】只去掉，後面照查
LABEL = re.compile(r"^[▲△▼]|^[文圖]\s*[：:／/]|^(?:記者|編譯|責任編輯|照片|示意圖|(?:圖片|影片|資料)來源|延伸閱讀|相關新聞|更多新聞)[^，。]{0,8}[：:／/]|"
                   r"^(?:以下|歡迎|感謝|謝謝)|如下$|[：:]$")
OPENING = re.compile(r"^(?:https?://\S+\s*|[#＃]\S+\s*|[【〔（(][^】〕）)]{0,30}(?:報導|記者|編譯|電)[】〕）)]\s*)+")
QUESTION = re.compile(r"[？?]\s*$|(?:嗎|呢)[。！]?$|^(?:為什麼|怎麼|難道|到底)")
OPINION = re.compile(r"我(?:覺得|認為|猜|想|希望|擔心)|個人(?:覺得|認為|看法)|(?<![以亞猶太])太(?![平陽空極子太])[\u4e00-\u9fff]{1,4}了|真的?是|"
                     r"離譜|誇張|可怕|荒謬|超扯|傻眼|笑死|期待|令人(?:擔憂|失望|振奮|期待)|大家(?:快|應該|要)|拜託|難以置信")
FUTURE_GUESS = re.compile(r"(?:恐怕|也許|或許|說不定|八成|搞不好|應該會)")
# 有這些字，才算說完一件事。只用來決定能不能在逗號切開，不用來決定要不要查：動詞永遠列不完
FACT = re.compile(r"宣布|推出|發布|上線|開放|停用|退役|下架|禁止|封鎖|限制|支援|支持|啟用|動土|完工|收購|投資|合作|採購|簽|延後|提前|"
                  r"延長|縮短|增加|減少|提高|降低|擴大|成立|關閉|裁員|開罰|起訴|通過|否決|"
                  r"取消|解除|公開|承認|否認|表示|指出|規劃|預計|將|已經|已|是|有|為|設|由|在|達|超過|不到|可以|不能|無法|沒有|不會|不影響|只")

# 逗號後面是另一件事的開頭：「但只支援英文」「API 也停用」
ANOTHER = re.compile(r"(?:但|而|並|且|也|連|同時|另外|不過|卻|API|OpenAI|Anthropic|Google)|.*(?:也|都|只|不|沒有|已)")


@dataclass
class Claim:
    text: str             # 補上主詞、可以單獨查的句子
    original: str         # 記者原本寫的句子
    parts: tuple          # 句子裡的分句。只要有一半是錯的，整句就不能說支持
    about: tuple = ()     # 句子自己沒寫主角時，前文說的是誰。連前文都看不出來，就是 None
    topic: str = ""       # 稿件標題


@dataclass
class Skipped:
    original: str
    reason: str


def split_sentences(text):
    """用句尾標點和換行切開。引號裡的句號不切，才不會把一段引述切成兩半。"""
    out, depth, start = [], 0, 0
    for i, c in enumerate(text):
        depth += (c in "「『（《") - (c in "」』）》")
        ended = c in "。！？；!?" or c == "」" and text[i - 1] in "。！？"      # 引述說完，這句也結束了
        if c == "\n" or ended and depth <= 0:
            out.append(text[start:i + 1])
            start, depth = i + 1, 0
    return [s.strip() for s in [*out, text[start:]] if len(s.strip()) > 1]


def split_parts(sentence):
    """「延遲降低了，但只支援英文」是兩件事，分開查才抓得到錯的那一半。

    太短的分句併回前一句。前一段話還沒說完也要併：「推薦系統這類開發，不在封鎖範圍內」「GPT-5.6 退役後，大家都不能用」，
    拆開就不知道在說誰、在說什麼時候。
    """
    parts = []
    for piece in re.split(r"[，；]", sentence.rstrip("。！？；!?")):
        piece = piece.strip()
        starts_new = ANOTHER.match(piece)
        unfinished = parts and (not FACT.search(parts[-1]) or parts[-1].endswith(("後", "前", "時")))
        if parts and (len(piece) < 6 or not starts_new or unfinished):
            parts[-1] += "，" + piece
        elif piece:
            parts.append(piece)
    return tuple(parts)


def leading(text):
    """一句話或標題的主角。下一句寫「該公司」或沒寫是誰時，拿它來補。兩家一起做的事，兩家都要記。"""
    names = list(dict.fromkeys(NAME.findall(text)))
    return "和".join(names[:2] if re.search(r"兩家|雙方|聯合(?![國報新])|共同", text) else names[:1])


def prepare(text, topic="", subject=None, original=""):
    """把一句話整理成主張。「等待期是 30 天」沒寫主角，要記下前文說的是誰，才不會拿別家的公告來比。
    subject 是前文最後提到的主角，沒給就看標題。
    """
    claim = Claim(text, original or text, split_parts(text), topic=topic)
    if not NAME.search(text) and not english_names(text) - PLAIN:
        about = set(NAME.findall(leading(topic) if subject is None else subject))
        for names in SAME:
            about |= set(names) if about & set(names) else set()
        claim.about = tuple(sorted(about)) or None
    return claim


def extract(text, topic=""):
    """回傳 (可以查的主張, 跳過的句子)。topic 是稿件標題。"""
    claims, skipped, subject = [], [], leading(topic)
    for original in split_sentences(text):
        body = OPENING.sub("", original).strip()
        if QUESTION.search(body):
            skipped.append(Skipped(original, "是問句，沒有說出一件可以對照的事"))
        elif OPINION.search(body) and not numbers(digits(body)):
            skipped.append(Skipped(original, "是個人意見或情緒，沒有對錯可查"))
        elif FUTURE_GUESS.search(body):
            skipped.append(Skipped(original, "是對未來的猜測，現在還沒有原文可以對照"))
        elif len(re.findall(r"\w", body)) < 6 or LABEL.search(body.strip("（）()。！ ")):
            skipped.append(Skipped(original, "太短，或只是署名、圖說和過場"))
        else:
            claim = body = re.sub(r"^(?:我(?:覺得|認為|聽說|看到)|聽說|據說|網傳|有人說)[，：]?\s*", "", body)
            found = PRONOUN.match(body)
            if found and subject and ("和" in subject or found[1] not in ("兩家公司", "雙方")):      # 只知道一家時，「兩家公司」補了反而錯
                claim = body[:found.start(1)] + subject + body[found.end(1):]
            claims.append(prepare(claim, topic, subject, original))
        subject = leading(body) or subject
    return claims, skipped
