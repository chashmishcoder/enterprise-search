# Hosted demo image: CPU only, works on x86 and ARM (Azure B2als_v2 / B2pls_v2, Oracle Ampere A1).
# The corpus, the cached document vectors and the query log are mounted at run time (deploy/docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src:/app \
    HF_HOME=/models/hf FASTEMBED_CACHE_PATH=/models/fastembed \
    ENTSEARCH_DEVICE=cpu ENTSEARCH_CONFIG=configs/deploy/cloud_cpu.yaml \
    ENTSEARCH_REQUIRE_VECTOR_CACHE=1 ENTSEARCH_TRUST_PROXY=1 ENTSEARCH_LOW_MEMORY=1 \
    OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false

WORKDIR /app
# CPU-only torch first, so sentence-transformers doesn't pull the multi-GB CUDA build.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
# Dependencies and models before the source, so a code change only rebuilds the last layers.
COPY pyproject.toml README.md ./
RUN python -c "import tomllib; d = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
    o = d['optional-dependencies']; print('\n'.join(d['dependencies'] + o['ml'] + o['ml-gpu'] + o['api']))" > /tmp/req.txt \
 && pip install -r /tmp/req.txt

# Bake the query embedder and the reranker into the image so a restart never waits on a download.
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('BAAI/bge-small-en-v1.5', device='cpu')" \
 && python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder as T; T('Xenova/ms-marco-MiniLM-L-6-v2')"

COPY src ./src
RUN pip install --no-deps -e .

COPY app ./app
COPY evals ./evals
COPY configs ./configs

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
# One worker: the index lives in process memory (~3.5-4 GB), a second worker would double it.
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-keep-alive", "30"]
