FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# Install Python dependencies first (CPU-only PyTorch wheel index is inside requirements.txt)
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# The following preloads encoder weights for use in rag.py
# ----------------------------------------------------------------------------------
# Define a shared Hugging Face cache path usable at build time and runtime
ENV HF_HOME=/opt/hf_cache
# Place AFTER installing Python packages and BEFORE `COPY . .`
# so routine code changes reuse this cached image layer
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" \
    && chmod -R a+rX "${HF_HOME}"
# Set AFTER the download step so runtime never contacts Hugging Face; make sure only local cache is used
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1
# ----------------------------------------------------------------------------------

# Run as non-root user
RUN useradd --create-home --shell /bin/bash appuser
COPY --chown=appuser:appuser . .
USER appuser

EXPOSE 8080

# Single worker ensures PyTorch, MiniLM, ONNX, embeddings, and BM25 load once per container.
# `exec` passes Cloud Run SIGTERM directly to uvicorn.
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]