"""把公開的模型和資料集下載到固定位置，約 2.5 GB。新電腦只要做一次。

版本寫死成一串代碼。作者之後更新檔案，這裡拿到的還是同一份，成績才有辦法重現。
已經下載過的會核對校驗碼，一樣就略過，所以中斷後再執行一次就會接著做。

執行：python -m evaluation.download
"""
from huggingface_hub import snapshot_download

from newsbrief.config import EMBED_MODEL, MULTILINGUAL_MODEL, ROOT
from .claim_data import DATA

MODEL = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
ASSETS = (                                       # 放哪裡、種類、名稱、版本、要哪些檔案
    (MULTILINGUAL_MODEL, "model", "intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3", MODEL),
    (EMBED_MODEL, "model", "BAAI/bge-small-zh-v1.5", "7999e1d3359715c523056ef9478215996d62a620", [*MODEL, "vocab.txt"]),
    (ROOT / "models/nli-xnli", "model", "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c", [*MODEL, "spm.model"]),
    (DATA / "cfever", "dataset", "IKMLab-team/cfever", "1f8fa4bd290832d7ad3109f49e347eb5dc77b7ad", ["*.jsonl"]),
    (DATA / "vitaminc", "dataset", "tals/vitaminc", "be6febb761b0b2807687e61e0b5282e459df2fa0", ["train.jsonl", "test.jsonl"]),
    (DATA / "xnli", "dataset", "facebook/xnli", "b8dd5d7af51114dbda02c0e3f6133f332186418e", ["en/*.parquet", "zh/*.parquet"]),
)


def main():
    for folder, kind, name, version, files in ASSETS:
        if name == "facebook/xnli" and len(list(folder.glob("*.parquet"))) == 6:
            print("略過", name)
            continue
        print("下載", name, "→", folder.relative_to(ROOT).as_posix(), flush=True)
        snapshot_download(name, repo_type=kind, revision=version, allow_patterns=files, local_dir=folder)
    for path in (DATA / "xnli").glob("??/*.parquet"):        # 每種語言一個資料夾，改成 en_train-….parquet 這種檔名
        path.replace(DATA / "xnli" / f"{path.parent.name}_{path.name}")


if __name__ == "__main__":
    main()
