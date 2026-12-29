FROM dustynv/pytorch:2.7-r36.4.0-cu128-24.04@sha256:4bb7f0a3852f86629ed271aaf6c4aa000305cc4e4673b8e9f334668ee1b22bc8
# Links the ghcr package to the repository.
LABEL org.opencontainers.image.source=https://github.com/taradix/tarachat

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y \
    python3-venv \
    curl \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /uvx /bin/

ENV UV_PYTHON_PREFERENCE=only-system \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /app

COPY uv.lock pyproject.toml ./
RUN uv sync --frozen --inexact --no-install-project --no-install-package torch --no-install-package numpy

# The project, editable, before its code: its commands and a .pth to /app.
# The code then comes last with nothing run on top of it, so a code change
# only adds that layer, without the base under it.
COPY *.rst ./
RUN mkdir tarachat && touch tarachat/__init__.py \
    && uv sync --frozen --inexact --no-install-package torch --no-install-package numpy

COPY --link . ./

EXPOSE 80
