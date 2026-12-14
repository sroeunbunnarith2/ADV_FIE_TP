FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 appuser
WORKDIR /app

# CPU-only PyTorch keeps the image small. For GPU, see the note in docker-compose.yml.
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

RUN mkdir -p /app/.cache/huggingface /app/models && chown -R appuser:appuser /app
USER appuser

# Pre-cache Model A weights at build time so the container starts offline-ready
ARG MODEL_A_ID=facebook/mms-tts-khm
RUN python -c "from transformers import VitsModel, VitsTokenizer; import sys; m=sys.argv[1]; VitsTokenizer.from_pretrained(m); VitsModel.from_pretrained(m); print('cached', m)" "${MODEL_A_ID}"

COPY --chown=appuser:appuser app.py .

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8501/_stcore/health').status==200 else 1)"

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
