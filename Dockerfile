# Multi-Arch Production Dockerfile for NeuroArm-Cloud (Arm64 Neoverse Optimized)
FROM python:3.11-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml setup.py /app/
RUN pip install --no-cache-dir --user -r requirements.txt

COPY . /app/
RUN pip install --no-cache-dir --user -e .

# Final Minimal Runtime Stage
FROM python:3.11-slim AS runtime

WORKDIR /app

ENV PATH=/root/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=8 \
    NEUROARM_ENV=production

COPY --from=builder /root/.local /root/.local
COPY . /app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

ENTRYPOINT ["python", "-m", "neuroarm.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
