"""把 deploy/pipeline.py 的步驟表，轉成 Vertex AI Pipelines 看得懂的檔案。

本機和雲端用同一份步驟表，所以不會有「我電腦上可以，搬上去就不行」的兩套流程。差別只有三個：
- 每一步在自己的容器裡跑。要顯示卡的步驟才配顯示卡，其他步驟不用付顯示卡的錢。
- 檔案放 Cloud Storage。Vertex AI 會把儲存桶掛在 /gcs 底下，程式照樣當成一般資料夾讀寫。
- 做過的步驟會自己跳過：產出資料夾用指紋命名，裡面有 done.json 就代表上次已經做完。

要先準備：把 data/、models/ 和 .runtime/ledger.duckdb 上傳到 gs://儲存桶/newsbrief/，並推送訓練用映像檔（見 Dockerfile）。
kfp 只有轉檔時用得到，所以不放進 requirements.txt，請裝在獨立的虛擬環境：python -m pip install kfp==2.14.6

執行：python -m deploy.vertex v3 --image asia-east1-docker.pkg.dev/專案/newsbrief/train:v3 --bucket 儲存桶名稱
產生 deploy/vertex-pipeline.yaml。

驗證到哪裡：用 KFP 的本機執行器在 CPU 容器裡跑完整條流程。訓練沿用本機顯示卡做好的結果，考試、打包、關卡重新執行，
答案和本機完全相同（results/pipeline.json）。還沒有在 Google Cloud 上開資源，顯示卡版的映像檔也還沒建過。
"""
import argparse
from pathlib import Path

from kfp import compiler, dsl

from .pipeline import plan


def script(home, folder, command, model):
    """容器裡要執行的指令，和本機完全相同，前後多了三件事：看是否做過、接上資料夾、做完留下記號。

    掛載的 Cloud Storage 不支援鎖定檔案，也不能從中間改寫，官方文件寫明不要拿來放資料庫。所以紀錄本先複製到容器自己的硬碟再讀。
    """
    return f"""set -e
began=$(date +%s)
if [ -f {folder}/done.json ]; then echo 沿用上次的結果; exit 0; fi
ln -sfn {home}/data data
ln -sfn {home}/models models
mkdir -p results/claims
cp {home}/runtime/ledger.duckdb /tmp/ledger.duckdb
cp {home}/results/claims/desk-dev.json results/claims/desk-dev.json
export NEWS_RUNTIME={home}/runtime NEWS_DATABASE_URL=/tmp/ledger.duckdb NEWS_CLAIM_MODEL={model}
python -m {" ".join(command)}
mkdir -p {folder}
echo "{{\\"seconds\\": $(($(date +%s) - began))}}" > {folder}/done.json"""


def component(step, image, text):
    def spec():
        return dsl.ContainerSpec(image=image, command=["sh", "-c"], args=[text])

    spec.__name__ = step.name                    # KFP 用函式名稱當步驟名稱
    return dsl.container_component(spec)


def build(image, bucket, version):
    home = f"/gcs/{bucket}/newsbrief"
    steps, model = plan(version, f"{home}/runtime")

    # 說明用英文。KFP 照作業系統的編碼存檔，中文版 Windows 會存成 Big5，雲端用 UTF-8 讀就失敗
    @dsl.pipeline(name="newsbrief-claims", description="train, export, exam, package, gate")
    def flow():
        tasks = {}
        for step, folder, command in steps:
            task = component(step, image, script(home, folder, command, model))()
            task.set_display_name(step.title)
            task.set_cpu_limit("8").set_memory_limit("32G")
            if step.gpu:
                task.set_accelerator_type("NVIDIA_TESLA_T4").set_accelerator_limit(1)
            if step.after:
                task.after(*(tasks[name] for name in step.after))
            tasks[step.name] = task
    return flow


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("version")
    p.add_argument("--image", required=True)
    p.add_argument("--bucket", required=True)
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("vertex-pipeline.yaml"))
    args = p.parse_args()
    compiler.Compiler().compile(build(args.image, args.bucket, args.version), str(args.out))
    print("寫入", args.out)
