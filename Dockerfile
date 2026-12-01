FROM ghcr.io/astral-sh/uv:0.9.13 AS uv
FROM python:3.12-slim
COPY --from=uv /uv /uvx /usr/local/bin/
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_FROZEN=1 \
    PATH=/opt/venv/bin:$PATH \
    TAU2_DATA_DIR=/workspace/data \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends git make ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY pyproject.toml uv.lock README.md LICENSE Makefile ./
COPY src ./src
RUN uv sync --frozen --extra education --extra dev
COPY scripts ./scripts
COPY tests ./tests
COPY docs ./docs
CMD ["python", "scripts/run_benchmark.py", "--help"]
