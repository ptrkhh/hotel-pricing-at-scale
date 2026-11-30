# Serving image for the batched pricing service. Build and HTTP smoke test verified
# on Docker Desktop (linux/arm64); container load testing is still pending -- see
# README "Limits of the measurements".
FROM python:3.13-slim

WORKDIR /app

COPY requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY pricing_model.pkl pricing_service.py serve.py ./

# Build-time model gate. Importing the module loads the artifact, asserts the
# feature set, hashes the file, and runs the warm-up prediction -- so a corrupt or
# version-mismatched pickle fails the build instead of the first live request.
RUN python -c "import pricing_service"

ENV PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus \
    PRICING_HOST=0.0.0.0 \
    PRICING_PORT=5001 \
    PRICING_WORKERS=4

EXPOSE 5001

# The root route proves the responding worker loaded the artifact and finished warm-up.
# urllib keeps it stdlib-only; the slim image has no curl.
HEALTHCHECK --interval=10s --timeout=2s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5001/').read()"

# serve.py, NOT `uvicorn --workers N`: the CLI's multi-worker path costs a flat ~40 ms
# per keep-alive request (see serve.py), and serve.py also clears
# PROMETHEUS_MULTIPROC_DIR so a previous container's dead workers are not scraped as live.
CMD ["python", "serve.py"]
