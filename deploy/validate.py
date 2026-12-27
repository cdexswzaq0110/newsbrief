"""只做結構檢查，不需要存取叢集。"""
from pathlib import Path
import kubernetes_validate
import yaml

for filename in ("gate.yaml", "postgres.yaml", "desk.yaml"):
    for doc in yaml.safe_load_all(Path(__file__).with_name(filename).read_text(encoding="utf8")):
        kubernetes_validate.validate(doc, "1.34.0", strict=True)
        print(doc["kind"], doc["metadata"]["name"], "OK")
