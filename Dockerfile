FROM python:3.12-slim AS base

# Non-root runtime user (least privilege inside the container).
RUN groupadd -r app && useradd -r -g app app

WORKDIR /srv/omniagent

ENV HF_HOME=/srv/omniagent/.cache/huggingface
RUN mkdir -p /srv/omniagent/.cache/huggingface && chown -R app:app /srv/omniagent

# Install CPU-only PyTorch first to avoid pulling multi-GB CUDA wheels.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip cache purge

COPY pyproject.toml ./
COPY app ./app
COPY alembic ./alembic
COPY alembic.ini ./
RUN pip install --no-cache-dir . && pip cache purge

ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2

RUN EMBEDDING_MODEL="${EMBEDDING_MODEL}" RERANKER_MODEL="${RERANKER_MODEL}" python -c "\
import os; \
from llama_index.embeddings.huggingface import HuggingFaceEmbedding; \
from sentence_transformers import CrossEncoder; \
HuggingFaceEmbedding(model_name=os.environ['EMBEDDING_MODEL']); \
CrossEncoder(os.environ['RERANKER_MODEL'], max_length=512)" \
    && chown -R app:app /srv/omniagent/.cache/huggingface

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
