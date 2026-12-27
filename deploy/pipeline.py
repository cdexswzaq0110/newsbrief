"""一條指令走完整個流程：訓練 → 匯出 → 考試 → 打包 → 關卡 → 部署，並記下每一步花多久。

為什麼不一步一步手動做：
1. 沒改到的步驟會自動跳過。每一步的產出放在用「指紋」命名的資料夾，指紋由指令、相關程式、前面步驟的指紋算出來。
   指紋一樣，代表做出來會是同樣的東西，直接沿用。只改判定規則時不用重新訓練，幾分鐘就知道變好還是變差。
2. 候選模型不會蓋掉正在用的。考得比現任版本差，或關卡沒過，就停在那裡，不會部署。
3. 同一份步驟表可以轉成 Vertex AI Pipelines 的格式（見 deploy/vertex.py），搬上雲端不用重寫。

執行：python -m deploy.pipeline v3               從訓練走到關卡，做過的自動跳過
     python -m deploy.pipeline v3 --deploy      關卡通過後，接著部署到本機 Kubernetes
     python -m deploy.pipeline v3 --dry-run     只列出哪些要做、哪些可以跳過
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from newsbrief.config import ROOT, RUNTIME

RULES = ("newsbrief/claims.py", "newsbrief/evidence.py", "newsbrief/facts.py", "newsbrief/judge.py", "newsbrief/verify.py")
TRAINING = ("evaluation/claim_data.py", "evaluation/train_claims.py",                    # 換資料、換起點模型，和改程式一樣要重新訓練
            "data/cfever/pairs-train.jsonl", "data/xnli/en_train-00000-of-00001.parquet", "data/xnli/zh_train-00000-of-00001.parquet",
            "data/vitaminc/train.jsonl", "data/vitaminc/zh_train.jsonl", "models/nli-xnli/model.safetensors")
SECOND = ("evaluation/second_opinion.py", "newsbrief/evidence.py", "data/own/lessons.jsonl", "models/e5-small/model.safetensors")
EXAM = ("evaluation/eval_claims.py", "evaluation/ai_claims.json", "newsbrief/check.py", "results/claims/desk-dev.json")


@dataclass(frozen=True)
class Step:
    name: str
    title: str
    command: str                 # {sharp}、{export} 這類名稱會換成該步驟的產出資料夾，{version} 換成版本名稱
    files: tuple = ()            # 這些檔案一改，這一步就要重做
    after: tuple = ()            # 要先完成哪些步驟
    gpu: bool = False


STEPS = (
    Step("sharp", "訓練：擅長抓矛盾的模型", "evaluation.train_claims --no-unrelated --epochs 2 --out {sharp}", TRAINING, gpu=True),
    Step("careful", "訓練：不會被不相干段落騙的模型", "evaluation.train_claims --epochs 2 --out {careful}", TRAINING, gpu=True),
    Step("mix", "把兩個模型平均", "evaluation.train_claims --average {sharp} {careful} --out {mix}", TRAINING, ("sharp", "careful")),
    Step("second", "訓練第二意見：分辨說法相反和根本沒提", "evaluation.second_opinion train {mix} --out {second}", SECOND, ("mix",), gpu=True),
    Step("export", "轉成 CPU 能跑的檔案並校準", "evaluation.export_claims {mix} --second {second} --out {export}", ("evaluation/export_claims.py",), ("mix", "second")),
    Step("exam", "端到端考試，和現任版本比", "evaluation.eval_claims desk --out {exam} --than results/claims/desk-dev.json", (*RULES, *EXAM), ("export",)),
    Step("release", "打包成不能改的版本", "newsbrief.release {version}", (*RULES, "newsbrief/release.py", "newsbrief/config.py", "data/news.duckdb"), ("exam",)),
    Step("gate", "關卡：固定考題重考，沒過就停", "evaluation.gate {runtime}/releases/{version} --out {gate}/gate.json", ("evaluation/gate.py",), ("release",)),
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plan(version, runtime):
    """替每一步算好指紋、產出資料夾和完整指令。本機和 Vertex AI 都用這個函式，只差在 runtime 放哪裡。"""
    mark, folder, out = {}, {}, []
    seen = {name: digest(ROOT / name) for step in STEPS for name in step.files}
    for step in STEPS:
        parts = [step.command, version if "{version}" in step.command else ""]
        parts += [seen[name] for name in step.files] + [mark[name] for name in step.after]      # 前面有變，後面就跟著變
        mark[step.name] = hashlib.sha256("\n".join(parts).encode()).hexdigest()[:12]
        folder[step.name] = f"{runtime}/pipeline/{step.name}-{mark[step.name]}"
        out.append((step, folder[step.name], step.command.format(runtime=runtime, version=version, **folder).split()))
    return out, folder["export"]


def run(version, deploy=False, dry=False, call=subprocess.run):
    """依序執行。回傳每一步的紀錄：做了還是跳過、花幾秒。"""
    steps, model = plan(version, RUNTIME.as_posix())
    packed = {step.name: Path(folder) / "done.json" for step, folder, _ in steps}["release"]
    if (RUNTIME / "releases" / version).exists() and not packed.exists():         # 一開始就說，不要等訓練完四十分鐘才失敗
        raise SystemExit(f"版本 {version} 已經有了，內容和這次不同。版本不能覆寫，請換一個名稱。做過的步驟會沿用，不用重頭來。")
    env, rows = os.environ | dict(PYTHONIOENCODING="utf-8", NEWS_CLAIM_MODEL=model), []
    for step, folder, command in steps:
        done = Path(folder) / "done.json"                                  # 整步做完才會有這個檔，做到一半中斷的不算
        row = dict(step=step.name, title=step.title, skipped=done.exists(), seconds=None)
        rows.append(row)
        print(("跳過　" if row["skipped"] else "要做　" if dry else "開始　") + step.title, flush=True)
        if row["skipped"]:
            row["seconds"] = json.loads(done.read_text(encoding="utf8"))["seconds"]
        elif not dry:
            begin = time.perf_counter()
            call([sys.executable, "-m", *command], cwd=ROOT, env=env, check=True)
            row["seconds"] = round(time.perf_counter() - begin, 1)
            done.parent.mkdir(parents=True, exist_ok=True)
            done.write_text(json.dumps(dict(command=command, seconds=row["seconds"], finished=time.strftime("%Y-%m-%d %H:%M:%S")), ensure_ascii=False), encoding="utf8")
    if deploy and not dry:
        begin = time.perf_counter()
        call(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "deploy/local.ps1", "-Version", version], cwd=ROOT, check=True)
        rows.append(dict(step="deploy", title="部署到本機 Kubernetes", skipped=False, seconds=round(time.perf_counter() - begin, 1)))
    return rows


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("version", help="新的版本名稱，例 v3")
    p.add_argument("--deploy", action="store_true", help="關卡通過後部署到本機 Kubernetes")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    result = run(args.version, args.deploy, args.dry_run)
    if not args.dry_run:
        for r in result:
            print(f"{r['title']}：{'沿用上次，省下' if r['skipped'] else '花了'} {r['seconds'] / 60:.1f} 分鐘")
        print(f"這次共花 {sum(r['seconds'] for r in result if not r['skipped']) / 60:.1f} 分鐘")
