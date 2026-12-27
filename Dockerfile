# 一份檔案做兩個映像檔，程式和套件版本一定相同，不會出現「訓練時對、上線卻不一樣」：
#   docker build -t newsbrief:v2 --build-arg RELEASE=v2 .                       上線用：CPU 版，附上模型
#   docker build -t newsbrief-train --target train --build-arg TORCH=cu124 .    訓練用：顯示卡版，給 Vertex AI Pipelines
FROM python:3.12-slim AS code
WORKDIR /app
ARG TORCH=cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 HF_HOME=/tmp/hf \
    NEWS_RUNTIME=/state OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/${TORCH} torch==2.6.0+${TORCH} \
    && pip install --no-cache-dir -r requirements.txt
COPY newsbrief/ newsbrief/
COPY evaluation/ evaluation/

FROM code AS train
RUN pip install --no-cache-dir --no-deps onnx==1.17.0

FROM code AS serve
ARG RELEASE=v1
ENV NEWS_BUNDLE=/app/releases/${RELEASE}
COPY .runtime/releases/${RELEASE}/ /app/releases/${RELEASE}/
# 沒有掛硬碟的地方（例如 Cloud Run），也要讓非管理員身分寫得進去
RUN mkdir /state && chown 10001:10001 /state
USER 10001:10001
EXPOSE 8080
CMD ["python", "-m", "uvicorn", "newsbrief.api:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]
