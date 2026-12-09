# syntax=docker/dockerfile:1
# One image for both things that run on the home server: the API (CPU) and
# the retrain job (GPU). Built there (x86_64), from the lock file, so the
# model is trained and served with the same library versions.
#
# With torch in the lock file the image is several GB: PyTorch's Linux
# wheels carry their own CUDA libraries. That is also why a slim Python
# base is enough; the host only provides the driver.

FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Dependencies first: this layer is rebuilt only when the lock file changes.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev


FROM python:3.13-slim-bookworm

RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=builder --chown=app:app /app/.venv ./.venv
COPY --from=builder --chown=app:app /app/src ./src

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1
USER app

# DuckDB fetches its S3 extension the first time it is asked for. Doing it
# here puts it in the image, so a running container never needs DuckDB's
# extension server.
RUN python -c "import duckdb; duckdb.connect().execute('INSTALL httpfs')"

EXPOSE 8000

# Listens on 0.0.0.0 inside the container; which host address it is
# published on is decided in compose.server.yaml.
CMD ["uvicorn", "b3_pulse.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
