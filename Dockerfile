FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# Install Tesseract OCR (English traineddata), PDF/image system libs, and curl for healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    libglib2.0-0 \
    libgl1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep the container image lean, then project requirements
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install -r requirements.txt

# Pre-download default sentence-transformers model so startup is instant and offline-resilient
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY app/ ./app/
COPY ui/ ./ui/
COPY scripts/ ./scripts/
COPY eval/ ./eval/
COPY docs/ ./docs/
COPY data/source_register.csv ./data/source_register.csv
COPY data/document_manifest.json ./data/document_manifest.json
COPY data/rule_registry_seed.csv ./data/rule_registry_seed.csv
COPY data/synthetic/ ./data/synthetic/

EXPOSE 8000 8501

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
