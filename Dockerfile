FROM python:3.14-slim AS assets
WORKDIR /build
COPY prepare_models.py stanford-model-v1.0.0.zip india-ev-model-v1.0.0.zip yolov8n.onnx ./
RUN python prepare_models.py --package

FROM python:3.14-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 PORT=8000
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN grep -E '^torch(vision)?==' requirements.txt > /tmp/cpu.txt \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu -r /tmp/cpu.txt \
    && pip install --no-cache-dir -r requirements.txt && pip check
COPY --from=assets /build/models/ ./
COPY app.py vision.py config.json sample.jpg LICENSE ./
COPY prepare_models.py train.py train_india.py MotorScope.ipynb India_EV.ipynb ./
COPY README.md Dockerfile .dockerignore ev_manifest.json ev_sources.json ./
COPY web/ web/
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --start-period=60s --interval=30s --timeout=5s CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/healthz',timeout=3)"
CMD ["sh", "-c", "exec python -m uvicorn app:app --host 0.0.0.0 --port \"$PORT\" --workers 1"]
