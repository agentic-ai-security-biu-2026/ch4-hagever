# Minimal, non-root, offline-at-runtime container for Policy Compiler (Law Parser + Police Proxy).
# compose.yaml also runs this image as the network-less `runner` service (python -m enforcer.runner).
# No torch, no transformers, no GUI libs. Optionally mount ./checkpoints via compose.checkpoints.yaml.
FROM docker.io/library/python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ENFORCER_HOST=0.0.0.0 \
    ENFORCER_PORT=8095 \
    ENFORCER_STATE_DIR=/var/lib/enforcer \
    PARSER_CORE=/app/checkpoints/core \
    PARSER_PACKS=/app/checkpoints/packs \
    PARSER_LANG_CONFIG=/app/checkpoints/lang_config.json

WORKDIR /app

# Runtime-only Apache-2.0 / MIT dependencies (pinned in requirements.txt) + offline spaCy model.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm -f /tmp/requirements.txt \
    && python -m spacy download en_core_web_sm

# Non-root user (UID/GID 10001) with writable state directory only; /app remains root-owned (read-only).
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home appuser \
    && mkdir -p /var/lib/enforcer /var/lib/enforcer-witness /var/lib/enforcer-runner /app/checkpoints/core /app/checkpoints/packs \
    && chown -R 10001:10001 /var/lib/enforcer /var/lib/enforcer-witness /var/lib/enforcer-runner

COPY parser/ /app/parser/
COPY enforcer/ /app/enforcer/
COPY policies/ /app/policies/
# Drop non-proxy CLI and test-generation helpers inside the container image to tighten the runtime TCB.
RUN rm -f /app/enforcer/regressions.py /app/enforcer/sandbox.py /app/enforcer/testgen.py && chmod -R a+rX /app

USER 10001:10001
EXPOSE 8095

CMD ["python", "-m", "enforcer.proxy"]
