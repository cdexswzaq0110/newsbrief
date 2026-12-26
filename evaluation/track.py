"""在獨立的 MLflow 環境中登記已檢查的離線模型與測試結果。"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import mlflow


def research_summary(folder):
    reports = {name: json.loads((folder / f"{name}.json").read_text(encoding="utf8"))
               for name in ("retrieve", "classify", "verify", "generate")}
    classification = reports["classify"]["句向量 + 邏輯迴歸"]
    verification = reports["verify"]["三道關卡（test）"]
    generation = reports["generate"]
    return {
        "tuned_recall10": reports["retrieve"]["test"]["混合＋時間"]["Recall@10"],
        "classify_top1": classification["第一名命中率"],
        "classify_top2": classification["前兩名命中率"],
        "classify_macro_f1": classification["macro-F1"],
        "verify_false_rejection": verification["正確"],
        "verify_number": verification["改數字"],
        "verify_opposite": verification["語意相反"],
        "verify_place": verification["換地名"],
        "rewrite_claims": generation["LLM 句數"],
        "rewrite_pass": generation["通過比例"]["系統回填"],
    }


def record(bundle, gate, research=None):
    raw = (bundle / "manifest.json").read_bytes()
    info = json.loads(raw)
    result = json.loads(gate.read_text(encoding="utf8"))
    if hashlib.sha256(raw).hexdigest() != result["snapshot"] or info["version"] != result["version"]:
        raise ValueError("報告與模型版本不一致")
    mlflow.set_tracking_uri("sqlite:///.runtime/experiments.db")
    mlflow.set_experiment("NewsBrief")
    with mlflow.start_run(run_name=info["version"]) as run:
        git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        changes = subprocess.run(["git", "status", "--porcelain"], capture_output=True, check=True)
        mlflow.set_tags({"revision": git.stdout.strip(), "dirty": bool(changes.stdout), "passed": result["passed"]})
        mlflow.log_params({**info["search"], "C": info["C"], "second": info["second"],
                           "index": info["index"], "seed": result["seed"], "split": result["split"],
                           "snapshot": result["snapshot"]})
        mlflow.log_metrics(result["metrics"])
        mlflow.log_artifact(str(gate))
        mlflow.log_artifact(str(bundle / "manifest.json"))
        if research:
            # 研究報告只供比較，不能用未經人工標註的改寫通過率決定發布。
            mlflow.log_metrics(research_summary(research))
            for name in ("retrieve", "classify", "verify", "generate"):
                mlflow.log_artifact(str(research / f"{name}.json"), artifact_path="research")
        if result["passed"]:
            # 這個版本指向受信任的本機檔案。查詢服務仍會重新校驗整包。
            client = mlflow.MlflowClient()
            name = "newsbrief-quote"
            if not any(m.name == name for m in client.search_registered_models()):
                client.create_registered_model(name)
            registered = client.create_model_version(name, bundle.resolve().as_uri(), run.info.run_id)
            client.set_registered_model_alias(name, "candidate", registered.version)
            print("candidate", registered.version)
        print("run", run.info.run_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("gate", type=Path)
    parser.add_argument("--research", type=Path, help="同一次重跑的四份研究報告目錄")
    args = parser.parse_args()
    record(args.bundle, args.gate, args.research)
