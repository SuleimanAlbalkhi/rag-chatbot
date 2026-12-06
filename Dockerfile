# Streamlit app and ingestion in one image. Ollama is NOT in the image: it runs on the host and is reached
# via host.docker.internal (see docker-compose.yml and DECISIONS.md D-028).
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Non-root: limits the damage if a dependency is ever compromised.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /data /app/documents \
    && chown appuser:appuser /data

COPY --chown=appuser:appuser app.py config.py ingest.py models.py observability.py rag_pipeline.py safe_markdown.py ./

ENV RAG_VECTOR_STORE_DIR=/data/vector_store \
    RAG_DOCUMENTS_DIR=/app/documents \
    RAG_OLLAMA_BASE_URL=http://host.docker.internal:11434 \
    # Keep the "no data leaving your machine" promise: Streamlit's browser usage statistics are off.
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health').read()" || exit 1

CMD ["streamlit", "run", "app.py"]
