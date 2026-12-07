# Build stage: install dependencies with uv
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml uv.lock README.md config.toml ./
COPY src/ /app/src/
RUN uv sync --frozen --no-dev

# Runtime stage
FROM python:3.12-slim
WORKDIR /app

ARG APP_VERSION=0.2.0
ARG APP_REVISION=unknown
LABEL org.opencontainers.image.title="clin-bed" \
      org.opencontainers.image.version="${APP_VERSION}" \
      org.opencontainers.image.revision="${APP_REVISION}"

COPY --from=builder /app/.venv /app/.venv

RUN apt-get update && apt-get install -y --no-install-recommends \
    bedtools \
    curl \
    zlib1g \
    libbz2-1.0 \
    liblzma5 \
    && rm -rf /var/lib/apt/lists/*

COPY src/ /app/src/
COPY config.toml /app/config.toml

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app"

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl --fail --silent http://127.0.0.1:8889/openapi.json > /dev/null || exit 1

CMD ["webapp"]
