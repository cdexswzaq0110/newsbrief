FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_HOME=/tmp/hf \
    NEWS_RUNTIME=/state OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0+cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY newsbrief/ newsbrief/
COPY evaluation/ evaluation/
ARG RELEASE=v1
ENV NEWS_BUNDLE=/app/releases/${RELEASE}
COPY .runtime/releases/${RELEASE}/ /app/releases/${RELEASE}/
USER 10001:10001
EXPOSE 8080
CMD ["python", "-m", "uvicorn", "newsbrief.api:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]
