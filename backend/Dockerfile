FROM dustynv/pytorch:2.7-r36.4.0-cu128-24.04@sha256:4bb7f0a3852f86629ed271aaf6c4aa000305cc4e4673b8e9f334668ee1b22bc8
# Links the ghcr package to the repository.
LABEL org.opencontainers.image.source=https://github.com/taradix/tarachat

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Upgrades only what Ubuntu's archive updated, not the CUDA packages from
# NVIDIA's repository, which the Jetson's driver pins.
RUN apt-get update \
    && apt list --upgradable 2>/dev/null | sed -n 's#^\([^/]*\)/[^ ]*noble-\(security\|updates\).*#\1#p' \
        | xargs -r apt-get install -y --only-upgrade \
    && apt-get install -y \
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

# Removes the base's packages the lock doesn't have, like Jupyter, except its
# CUDA torch and numpy, then checks those still import.
RUN uv export --frozen --no-hashes --no-header --no-annotate --no-emit-project \
        | sed -n 's/^\([A-Za-z0-9._-]*\)==.*/\1/p' | tr 'A-Z_.' 'a-z--' | sort -u > /tmp/locked \
    && uv pip list --python /opt/venv/bin/python --format freeze \
        | sed 's/==.*//' | tr 'A-Z_.' 'a-z--' | sort -u > /tmp/installed \
    && comm -23 /tmp/installed /tmp/locked | grep -vx -e torch -e numpy -e tarachat \
        | xargs -r uv pip uninstall --python /opt/venv/bin/python \
    && rm /tmp/locked /tmp/installed \
    && /opt/venv/bin/python -c "import numpy, sentence_transformers, torch"

COPY --link . ./

EXPOSE 80
