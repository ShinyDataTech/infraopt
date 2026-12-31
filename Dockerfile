FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

COPY .python-version pyproject.toml ./
COPY packages ./packages
COPY benchmarks ./benchmarks
COPY apps ./apps

RUN uv sync --no-dev

EXPOSE 8501
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["uv", "run", "streamlit", "run", "apps/streamlit-infrastructure-studio/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
