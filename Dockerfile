FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/app \
    HOST=0.0.0.0 \
    PORT=8000 \
    FORWARDED_ALLOW_IPS=127.0.0.1

WORKDIR /app

# Chromium requires libatomic.so.1 during Playwright's browser installation.
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && printf 'Acquire::Retries "2";\nAcquire::https::Timeout "20";\n' > /etc/apt/apt.conf.d/99draftwork-downloads \
    && apt-get update \
    && apt-get install -y --no-install-recommends libatomic1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
# Pillow temporarily builds from the pinned upstream security fix.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libfreetype6 libjpeg62-turbo zlib1g gcc libc6-dev libfreetype-dev libjpeg62-turbo-dev zlib1g-dev \
    && python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && apt-get purge -y --auto-remove gcc libc6-dev libfreetype-dev libjpeg62-turbo-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# Install the version-matched headless Chromium runtime and its Linux font /
# shared-library dependencies for deterministic server-side PDF exports.
RUN python -m playwright install --with-deps chromium \
    && rm -rf /var/lib/apt/lists/*

# Only tokenizer assets are needed. Model inference runs on OpenRouter.
ENV BGE_M3_TOKENIZER_PATH=/opt/draftwork/bge-m3-tokenizer
RUN python -c "import os; from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', revision='5617a9f61b028005a4858fdac845db406aefb181', local_dir=os.environ['BGE_M3_TOKENIZER_PATH'], allow_patterns=['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'sentencepiece.bpe.model'])" \
    && chmod -R a+rX "$BGE_M3_TOKENIZER_PATH"

# Keep these ARGs after the dependency layer so changing the source revision
# does not invalidate cached pip installs.
ARG GIT_COMMIT=unknown
ARG SOURCE_FINGERPRINT=unknown
ENV APP_GIT_COMMIT=$GIT_COMMIT \
    APP_SOURCE_FINGERPRINT=$SOURCE_FINGERPRINT

COPY app/ app/
COPY FrontEnd/ FrontEnd/
COPY migrations/ migrations/
COPY alembic.ini ./

RUN addgroup --system --gid 10001 app \
    && adduser --system --uid 10001 --ingroup app --home /home/app app \
    && mkdir -p /app/data /app/tmp /home/app/.cache/huggingface \
    && chown -R app:app /app /home/app

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "from urllib.request import Request, urlopen; urlopen(Request('http://127.0.0.1:8000/health/ready', headers={'X-Forwarded-Proto': 'https'}), timeout=3)"]

ENTRYPOINT ["sh", "-ec", "case \"$1\" in uvicorn|celery) alembic current --check-heads ;; esac; exec \"$@\"", "--"]
CMD ["uvicorn", "app.api.main:application", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers", "--no-access-log"]
