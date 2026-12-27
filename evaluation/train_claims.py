"""微調查證模型：給它主張和證據，判斷支持、證據不足或矛盾。

起點是已經學過多語 NLI 的 mDeBERTa，再教它三件事：同主題不等於支持、差一個字可能相反、不相干的段落要說證據不足。

正式版是兩個模型的平均。只差有沒有補「不相干」的題目：沒補的擅長抓矛盾，但會被不相干的段落騙；有補的不會亂扯，但太保守。
  python -m evaluation.train_claims --no-unrelated --epochs 2 --out .runtime/train/sharp
  python -m evaluation.train_claims --epochs 2 --out .runtime/train/careful
  python -m evaluation.train_claims --average .runtime/train/sharp .runtime/train/careful --out .runtime/train/mixed

試過但沒有採用：--titles 加上 xnli-zh（一半的原文前面加標題，再補中文對中文的題目，和上線的格式一致）。
端到端平均從 .883 掉到 .826；拿它去平均也只有 .866～.870。每次實驗的比較在 results/claims/training.json。
"""
import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from newsbrief.config import ROOT, SEED
from .claim_data import LABELS, cfever, titled, unrelated, vitaminc_cross, xnli_cross

BASE = ROOT / "models/nli-xnli"
LIMIT = 320                       # 主張加證據最多 320 個 token，超過就截掉證據尾端


def cfever_examples(rng, titles=False):
    """每一輪重新抽證據的組合方式。三類的句數分布相同，模型就不能靠長短猜答案。"""
    def join(row, sentences):
        pages = {row["page"][s] for s in sentences}                      # 全部來自同一頁，才有唯一的標題可以加
        text = "".join(sentences)
        return titled(text, pages.pop() if len(pages) == 1 else "", rng) if titles else text

    out = []
    for row in cfever("train"):
        mixed = rng.random() < .5
        if row["gold"]:
            evidence = row["gold"] + (rng.sample(row["other"], min(len(row["other"]), rng.randint(1, 3))) if mixed else [])
            rng.shuffle(evidence)
            out.append((join(row, evidence), row["claim"], row["label"]))
            if row["other"] and rng.random() < .25:      # 同主題但沒有答案的句子：證據不足
                out.append((join(row, row["other"][:rng.randint(1, 3)]), row["claim"], 1))
        elif row["near"]:
            n = rng.choices((1, 2, 3), (.62, .28, .10))[0] + (rng.randint(1, 3) if mixed else 0)
            evidence = row["near"][:n]
            rng.shuffle(evidence)
            out.append((join(row, evidence), row["claim"], 1))
    return out


def examples(names, epoch, far=True, titles=False):
    """far：要不要補「不相干的原文 → 證據不足」的題目。titles：要不要在一半的原文前面加上標題。"""
    rng = random.Random(SEED + epoch)
    out = []
    if "cfever" in names:
        out += cfever_examples(rng, titles)
    if "xnli" in names:
        rows = xnli_cross("train", 60000)[epoch * 15000:(epoch + 1) * 15000]
        out += [(r["evidence"], r["claim"], r["label"]) for r in rows] + (unrelated(rows, 3000, rng) if far else [])
    if "xnli-zh" in names:                                               # 前兩輪沒用到的題目，前提也換成中文
        rows = xnli_cross("train", 60000, "zh")[30000 + epoch * 12000:30000 + (epoch + 1) * 12000]
        out += [(r["evidence"], r["claim"], r["label"]) for r in rows]
    if "vitaminc" in names:
        rows = vitaminc_cross("train")
        if titles:
            rows = [r | dict(evidence=titled(r["evidence"], r["page"], rng)) for r in rows]
        # 這份資料幾乎沒有「證據不足」，補到三類一樣多
        out += [(r["evidence"], r["claim"], r["label"]) for r in rows] + (unrelated(rows, len(rows) // 2, rng) if far else [])
    rng.shuffle(out)
    return out


def batches(rows, tok, size, budget, rng):
    """長度相近的放同一批，少補空白。每批的 token 總數有上限，長句自動少放幾題，才不會用光顯示卡記憶體。"""
    length = [min(len(x), LIMIT) for x in tok([r[0] for r in rows], [r[1] for r in rows])["input_ids"]]
    groups = []
    for s in range(0, len(rows), size * 50):
        block, longest = [], 0
        for i in sorted(range(s, min(s + size * 50, len(rows))), key=length.__getitem__):
            longest = max(longest, length[i])
            if block and (len(block) == size or longest * (len(block) + 1) > budget):
                groups.append(block)
                block, longest = [], length[i]
            block.append(rows[i])
        groups.append(block)
    rng.shuffle(groups)
    return groups


def average(folders, out):
    """把同一個起點訓練出來的模型，參數直接取平均（叫做 model soup）。不用再訓練，常比其中任何一個都穩。"""
    from safetensors.torch import load_file, save_file
    states = [load_file(folder / "model.safetensors") for folder in folders]
    mixed = {k: (sum(s[k].float() for s in states) / len(states)).half() if v.is_floating_point() else v for k, v in states[0].items()}
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in mixed.items()}, out / "model.safetensors", metadata=dict(format="pt"))
    for path in folders[0].iterdir():
        if path.suffix == ".json" and path.name != "training.json":
            shutil.copy2(path, out / path.name)
    recipe = [json.loads((folder / "training.json").read_text(encoding="utf8")) for folder in folders]
    (out / "training.json").write_text(json.dumps(dict(average=recipe), indent=2, ensure_ascii=False), encoding="utf8")


def train(names, out, base=BASE, epochs=3, size=32, budget=4096, rate=2e-5, max_steps=None, far=True, titles=False):
    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)
    torch.cuda.set_per_process_memory_fraction(.85)   # 超過就報錯，不要溢出到主記憶體，那會慢三倍以上
    tok = AutoTokenizer.from_pretrained(base)
    names_by_id = dict(enumerate(("entailment", "neutral", "contradiction")))
    model = AutoModelForSequenceClassification.from_pretrained(
        base, dtype=torch.float32, id2label=names_by_id, label2id={v: k for k, v in names_by_id.items()}).cuda().train()
    plan = [batches(examples(names, e, far, titles), tok, size, budget, random.Random(SEED + e)) for e in range(epochs)]
    total = min(sum(map(len, plan)), max_steps or 10**9)
    print("每輪題數", [sum(map(len, p)) for p in plan], "步數", total, flush=True)
    keep = ("bias", "LayerNorm.weight")
    groups = [dict(params=[p for n, p in model.named_parameters() if not n.endswith(keep)], weight_decay=.01),
              dict(params=[p for n, p in model.named_parameters() if n.endswith(keep)], weight_decay=0)]
    optimizer = torch.optim.AdamW(groups, lr=rate, fused=True)
    schedule = get_linear_schedule_with_warmup(optimizer, int(total * .06), total)
    start, step, running = time.time(), 0, []
    for group in (g for p in plan for g in p):
        if step == total:
            break
        evidence, claim, label = zip(*group)
        enc = tok(list(evidence), list(claim), truncation="only_first", max_length=LIMIT, padding=True,
                  pad_to_multiple_of=32, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc).logits
        loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor(label, device="cuda"))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(), schedule.step(), optimizer.zero_grad(set_to_none=True)
        step += 1
        running.append(loss.item())
        if step % 100 == 0:
            print(f"{step}/{total} loss {np.mean(running[-100:]):.4f} {(time.time() - start) / step:.3f} 秒/步", flush=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model.half().save_pretrained(out)
    tok.save_pretrained(out)
    (out / "training.json").write_text(json.dumps(dict(
        base=Path(base).name, data=names, unrelated=far, titles=titles, epochs=epochs, batch=size, budget=budget, rate=rate, seed=SEED, steps=step,
        labels=LABELS, loss=round(float(np.mean(running[-200:])), 4), minutes=round((time.time() - start) / 60, 1),
        torch=torch.__version__), indent=2, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="cfever,xnli,vitaminc")
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--out", type=Path, default=ROOT / "models/claim-nli")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--budget", type=int, default=4096, help="每批最多幾個 token；顯示卡記憶體不夠就調小")
    p.add_argument("--steps", type=int, help="只跑幾步，用來測速度")
    p.add_argument("--no-unrelated", action="store_true", help="不補「不相干的原文」這種題目")
    p.add_argument("--titles", action="store_true", help="一半的原文前面加上「來源｜標題」，和上線時的格式一致")
    p.add_argument("--average", type=Path, nargs="+", help="不訓練，把這幾個模型的參數取平均")
    args = p.parse_args()
    if args.average:
        average(args.average, args.out)
    else:
        train(args.data.split(","), args.out, args.base, args.epochs, budget=args.budget, max_steps=args.steps, far=not args.no_unrelated, titles=args.titles)
