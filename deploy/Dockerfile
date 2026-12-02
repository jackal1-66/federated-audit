# Image for the federated-audit server and clients (CPU only).
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends iproute2 util-linux \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.13.12

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
COPY configs ./configs
RUN uv sync --locked --no-dev --extra cpu --extra deploy \
 && rm -rf /root/.cache

ENV PATH="/app/.venv/bin:$PATH" FEDERATED_AUDIT_HOME=/fa
# Processes run as the host user that owns the mounted keys and data, not root.
RUN mkdir -p /fa && chmod 1777 /fa
COPY deploy/entrypoint.sh /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
