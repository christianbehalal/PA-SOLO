# Dockerfile
FROM python:3.10-slim

# 1) Déps OS minimales
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential poppler-utils libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# 2) Dossier app
WORKDIR /app
COPY . /app

# 3) Déps Python
# PIN transformers/torch pour compat Windows->Linux cohérent
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt \
 || true

# 4) Variables (chemins artefacts)
ENV SPM_PATH=/app/artifacts/spm/spm.model \
    CKPT_PATH=/app/artifacts/summarizer_v1/best_ema.pt \
    QG_DIR=/app/artifacts/qg_mt5

# 5) Serveur prod (Flask via waitress ou gunicorn)
RUN pip install --no-cache-dir gunicorn

EXPOSE 7860
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:7860", "app:app"]
