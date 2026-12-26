"""步驟 4：從檢索到的報導挑出證據句。加上 --rewrite 時，再請 LLM 改寫成背景重點。"""
import re
from dataclasses import dataclass

from .config import LLM_MODEL

PROMPT = """你是新聞編輯的資料助理。記者收到一則剛發生、尚未查證的線索，請根據下面的舊報導整理背景重點。

規則：
1. 只能使用【資料】裡的內容，不可以加入你自己知道的事。
2. 寫 3 到 5 點，每點一句完整的話，不要小標題。句尾用方括號標出資料編號，格式如：- 某地在2015年3月2日發生火災，造成3人受傷。[2]
3. 人名、地名、日期、數字必須和資料完全相同。不同資料的數字不可以混在同一點。
4. 這些是過去的事件，要寫出日期，不可以寫成這次事件的最新情況。

【線索】{lead}

【資料】
{evidence}

【背景重點】"""


@dataclass
class Evidence:
    article_id: int
    title: str
    date: str
    sentence: str

    @property
    def day(self):
        y, m, d = self.date.split("-")
        return f"{y}年{int(m)}月{int(d)}日"

    @property
    def text(self):
        """查核時的比對範圍：日期、標題和句子本身。"""
        return f"{self.day}《{self.title}》{self.sentence}"


def split_sentences(body):
    parts = re.findall(r"[^。！？\n]+[。！？]?[」』”]?", body)
    return [p.strip() for p in parts if 12 <= len(p.strip()) <= 160]


def pick_evidence(lead, hits, embedder, per_article=2):
    """每篇報導取開頭句，加上和線索最像的句子。逐句標出處，查核才有明確對象。"""
    evidence = []
    lead_vector = embedder.encode_query([lead])[0]
    for row in hits.itertuples():
        sentences = split_sentences(row.body)
        if not sentences:
            continue
        order = (embedder.encode(sentences) @ lead_vector).argsort()[::-1]
        chosen = sorted(set([0] + [int(i) for i in order[:per_article]]))[:per_article + 1]
        evidence += [Evidence(int(row.id), row.title, str(row.date)[:10], sentences[i]) for i in chosen]
    return evidence


def parse_points(text, n_evidence):
    """把 LLM 輸出拆成 [(句子, 資料編號或 None)]。編號不存在就視為沒有出處。"""
    points, seen = [], set()
    for line in text.splitlines():
        line = line.replace("**", "")
        cites = [int(x) for x in re.findall(r"\[(\d+)\]", line)]
        claim = re.sub(r"\[\d+\]", "", line)
        claim = re.sub(r"^\s*(?:[-*•]|\d+[.、)])\s*", "", claim).strip()
        claim = re.sub(r"\s*。[\s。]*$", "。", claim)
        if cites and claim and claim[-1] not in "。！？」』）":  # 有標出處的才補句號
            claim += "。"
        if len(claim) >= 8 and claim not in seen and claim[-1] in "。！？」』）":  # 沒有句尾標點的是小標題
            seen.add(claim)
            valid = [c for c in cites if 1 <= c <= n_evidence]
            points.append((claim, valid[0] - 1 if valid else None))
    return points


class Writer:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .prepare import ToTraditional
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(LLM_MODEL, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL, torch_dtype=torch.float16 if self.device == "cuda" else torch.float32).to(self.device).eval()
        self.to_traditional = ToTraditional(map(chr, range(0x4E00, 0xA000)))

    def write_many(self, jobs, max_new_tokens=400):
        """jobs = [(線索, [Evidence, ...]), ...]，回傳每個線索的 [(句子, 證據位置)]。"""
        prompts = []
        for lead, evidence in jobs:
            listing = "\n".join(f"[{i}]（{e.day}報導）{e.sentence}" for i, e in enumerate(evidence, 1))
            message = [{"role": "user", "content": PROMPT.format(lead=lead, evidence=listing)}]
            prompts.append(self.tok.apply_chat_template(message, tokenize=False, add_generation_prompt=True))
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None)
        results = []
        for ids, (_, evidence) in zip(out[:, enc["input_ids"].shape[1]:], jobs):
            text = self.to_traditional(self.tok.decode(ids, skip_special_tokens=True))
            if self.tok.eos_token_id not in ids:  # 寫到長度上限被切斷，最後一句不完整，丟掉
                text = text.rpartition("\n")[0]
            results.append(parse_points(text, len(evidence)))
        return results
