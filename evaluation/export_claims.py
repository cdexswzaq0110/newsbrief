"""把訓練好的查證模型變成可以部署的檔案：轉 ONNX → 量化 → 檢查 → 校準 → 寫下門檻。

為什麼要做：訓練好的模型要靠 PyTorch 和顯示卡，檔案也大。轉完之後一般 CPU 就能跑。
- ONNX：把模型的計算步驟存成通用格式，換一套程式也讀得懂。
- 量化：權重從 32 位元小數改存成 8 位元整數，檔案變小。這裡只壓「字典表」（每個字對應的向量，佔一半以上）。
  全部都壓的話檔案更小，但調整組抽 200 題，正確率從 .82 掉到 .68：這個模型內部有少數特別大的數字，
  整層共用一把 8 位元的尺，其他數字就全被擠在一起。所以量化完一定要和原本的模型對答案。
- 溫度校準：模型說 0.9 的時候，實際對的比例通常沒有 0.9。除以一個大於 1 的溫度，讓它不要過度自信。

執行前先裝轉檔工具。直接裝會連帶升級 NumPy、弄壞其他功能，所以放在獨立資料夾，只有這支程式會用到：
  python -m pip install --no-deps --target .runtime/onnx onnx==1.17.0
執行：python -m evaluation.export_claims 訓練輸出的資料夾 --second 第二意見的資料夾 --out models/claim-nli
"""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from newsbrief.config import ROOT, RUNTIME, SEED
from .claim_data import cfever, given_evidence
from .eval_claims import decide

# 開發組選出的門檻：支持要七成把握，矛盾要四成。錯說「有根據」比漏掉更糟，所以支持的門檻比較高
SUPPORT_AT, REFUTE_AT = 0.7, 0.4
sys.path.append(str(RUNTIME / "onnx"))       # 加在最後面，其他套件仍用原本環境的版本


def export(folder, target):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder, dtype=torch.float32).eval()

    class Logits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

    sample = tok(["原文第一段。", "The second passage is longer than the first."], ["主張一", "主張二"], padding=True, return_tensors="pt")
    axes = {name: {0: "batch", 1: "length"} for name in ("input_ids", "attention_mask")} | {"logits": {0: "batch"}}
    with torch.inference_mode():
        torch.onnx.export(Logits(), (sample["input_ids"], sample["attention_mask"]), str(target), opset_version=17,
                          input_names=["input_ids", "attention_mask"], output_names=["logits"], dynamic_axes=axes)


def quantize(full, target):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(full), str(target), weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"])


def original(folder, pairs):
    """用還沒轉檔的模型算一次，當作對答案的標準。"""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok, model = AutoTokenizer.from_pretrained(folder), AutoModelForSequenceClassification.from_pretrained(folder, dtype=torch.float32).eval()
    with torch.inference_mode():
        return np.stack([model(**tok(e, c, truncation="only_first", max_length=320, return_tensors="pt")).logits.softmax(1)[0].numpy() for e, c in pairs])


def temperature(scores, labels):
    """讓正確答案的平均對數機率最高的溫度。只調整把握的大小，不會改變哪一個最高。"""
    def loss(t):
        z = np.log(np.clip(scores, 1e-9, 1)) / t
        z -= np.log(np.exp(z).sum(1, keepdims=True))
        return -z[np.arange(len(labels)), labels].mean()
    return round(float(min(np.arange(.6, 3.01, .05), key=loss)), 2)


def calibration_error(scores, labels, bins=10):
    """把題目依把握分成十組，比較每組的平均把握和實際答對率，差距越小越誠實。"""
    sure, right = scores.max(1), scores.argmax(1) == labels
    group = np.minimum((sure * bins).astype(int), bins - 1)
    return float(sum(abs(sure[group == b].mean() - right[group == b].mean()) * (group == b).mean() for b in range(bins) if (group == b).any()))


def version_of(folder):
    """版本名稱從檔案內容算出來。主模型或第二意見只要有一個不同，名稱就不同，才知道每一筆判定是誰做的。"""
    from newsbrief.release import file_hash
    marks = "".join(file_hash(folder / name) for name in ("model.onnx", "second.json") if (folder / name).exists())
    return "claim-" + hashlib.sha256(marks.encode()).hexdigest()[:10]


def write_exam(folder, size=200):
    """隨模型附一份固定考卷。換機器、換版本時重考一次，分數掉了或答案變了就不能上線（見 evaluation/gate.py）。"""
    from newsbrief.judge import ClaimModel
    rows, model = cfever("test"), ClaimModel(folder)
    rows = [rows[i] for i in np.random.default_rng(SEED).choice(len(rows), size, replace=False)]
    pairs = [("".join(given_evidence(r)), r["claim"]) for r in rows]
    exam = [dict(evidence=e, claim=c, label=r["label"], answer=int(a))
            for (e, c), r, a in zip(pairs, rows, decide(model(pairs), model.settings))]
    (folder / "exam.json").write_text(json.dumps(exam, ensure_ascii=False, indent=0), encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path, help="train_claims 的輸出資料夾")
    p.add_argument("--second", type=Path, help="second_opinion 的輸出資料夾。不給就沒有第二意見")
    p.add_argument("--out", type=Path, default=ROOT / "models/claim-nli")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        full = Path(work) / "full.onnx"
        export(args.folder, full)
        quantize(full, args.out / "model.onnx")
        print(f"檔案 {full.stat().st_size / 1e6:.0f} MB → {(args.out / 'model.onnx').stat().st_size / 1e6:.0f} MB")
    for name in ("tokenizer.json", "training.json"):
        shutil.copy2(args.folder / name, args.out / name)
    if args.second:
        shutil.copy2(args.second / "second.json", args.out / "second.json")
    settings = dict(temperature=1.0, support_at=SUPPORT_AT, refute_at=REFUTE_AT, version="uncalibrated")
    (args.out / "decision.json").write_text(json.dumps(settings), encoding="utf8")
    from newsbrief.judge import ClaimModel
    rows = cfever("tune")
    labels = np.array([r["label"] for r in rows])
    pairs = [("".join(given_evidence(r)), r["claim"]) for r in rows]
    model = ClaimModel(args.out)
    few = [pairs[i] for i in np.random.default_rng(SEED).choice(len(pairs), 100, replace=False)]
    before, after = original(args.folder, few), model(few)
    same = float((before.argmax(1) == after.argmax(1)).mean())
    print(f"和原本的模型對答案：100 題相同 {same:.0%}，機率平均差 {np.abs(before - after).mean():.4f}", flush=True)
    if same < .95:
        raise SystemExit("轉檔後答案變太多，先不要部署。請檢查量化方式。")
    scores = model(pairs)
    t = temperature(scores, labels)
    settings |= dict(temperature=t, version=version_of(args.out))
    (args.out / "decision.json").write_text(json.dumps(settings, indent=2), encoding="utf8")
    cooled = scores ** (1 / t)
    cooled /= cooled.sum(1, keepdims=True)
    print(f"調整組正確率 {(scores.argmax(1) == labels).mean():.4f}；溫度 {t}；"
          f"校準誤差 {calibration_error(scores, labels):.3f} → {calibration_error(cooled, labels):.3f}；版本 {settings['version']}")
    write_exam(args.out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
