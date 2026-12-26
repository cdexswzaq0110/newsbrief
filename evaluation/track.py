"""在獨立的 MLflow 環境中登記已檢查的離線模型與測試結果。"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import mlflow


def record(bundle, gate):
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
    args = parser.parse_args()
    record(args.bundle, args.gate)
