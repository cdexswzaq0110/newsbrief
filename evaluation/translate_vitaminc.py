"""把 VitaminC 的英文主張翻成繁中，英文證據保留原樣。查證台的主張是中文、公告是英文，教材也要長這樣。

翻譯用本機的 Ollama 執行，不會把資料送出去。先準備：
1. 從 https://huggingface.co/datasets/tals/vitaminc 下載 train.jsonl、test.jsonl，放到 data/vitaminc/
2. 安裝 Ollama，再執行 ollama pull hf.co/tencent/Hy-MT3-7B-GGUF:Q4_K_M

執行：python -m evaluation.translate_vitaminc
結果寫到 data/vitaminc/zh_train.jsonl（800 組）和 zh_test.jsonl（300 組）。每翻完四組就存檔，中斷後再執行會接著做。

已知的缺點：翻譯會出錯，測試題也是同一個模型翻的，所以 VitaminC 的成績要保守看。
"""
import json
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import httpx

from newsbrief.config import SEED
from .claim_data import DATA

FOLDER = DATA / "vitaminc"
MODEL = "hf.co/tencent/Hy-MT3-7B-GGUF:Q4_K_M"
PROMPT = "把下面的文本翻譯成繁體中文，不要額外解釋。\n\n{}"


def clean(text):
    """原始資料的標點前後有空白，括號寫成 -LRB- 和 -RRB-，先還原成平常的英文。"""
    text = re.sub(r"([(])\s+", r"\1", text.replace("-LRB-", "(").replace("-RRB-", ")"))
    return re.sub(r"\s+([.,;:!?%)])", r"\1", text).replace("( )", "").replace("()", "").strip()


def cases(split, count):
    """只挑「兩個主張配兩份證據」的完整組合：同一句話在一份證據下是支持，在另一份下是矛盾。"""
    groups = defaultdict(list)
    with (FOLDER / f"{split}.jsonl").open(encoding="utf8") as f:
        for row in map(json.loads, f):
            if row["revision_type"] == "real":
                groups[row["case_id"]].append(row)
    keep = sorted(k for k, rows in groups.items()
                  if len(rows) == 4 and len({r["claim"] for r in rows}) == 2
                  and {"SUPPORTS", "REFUTES"} <= {r["label"] for r in rows} and all(len(r["evidence"]) < 600 for r in rows))
    random.Random(SEED).shuffle(keep)
    return [(k, groups[k]) for k in keep[:count]]


def translate(text):
    reply = httpx.post("http://127.0.0.1:11434/api/generate", timeout=180, json=dict(
        model=MODEL, prompt=PROMPT.format(text), stream=False, options=dict(temperature=0, num_predict=200, num_ctx=1024)))
    return reply.raise_for_status().json()["response"].strip()


def main():
    for split, count in (("test", 300), ("train", 800)):
        path = FOLDER / f"zh_{split}.jsonl"
        done = {json.loads(line)["case"] for line in path.open(encoding="utf8")} if path.exists() else set()
        todo = [c for c in cases(split, count) if c[0] not in done]
        print(f"{split}：已完成 {len(done)} 組，還有 {len(todo)} 組")
        with path.open("a", encoding="utf8") as out, ThreadPoolExecutor(2) as pool:
            for i in range(0, len(todo), 4):
                part = todo[i:i + 4]
                claims = list(dict.fromkeys(clean(r["claim"]) for _, rows in part for r in rows))
                zh = dict(zip(claims, pool.map(translate, claims)))
                for key, rows in part:
                    out.write(json.dumps(dict(case=key, rows=[
                        dict(claim_en=clean(r["claim"]), claim=zh[clean(r["claim"])], evidence=clean(r["evidence"]), label=r["label"])
                        for r in rows]), ensure_ascii=False) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
