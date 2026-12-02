# Hosted MAQAM AI studio: one container serves the website and the API.
# Model files are NOT in this image or in the public repository; deploy/start.sh downloads them at start-up
# from a private repository (see deploy/README.md).

FROM node:22-slim AS frontend
WORKDIR /build
COPY app/frontend/package.json app/frontend/package-lock.json ./
RUN npm ci
COPY app/frontend/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MAQAM_STATIC_DIR=/app/static OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6" \
 && pip install "fastapi>=0.115,<1" "pydantic>=2.9,<3" "uvicorn>=0.34,<1" "numpy>=2,<3" "mido>=1.3,<2"
COPY src/ src/
COPY app/backend/ app/backend/
COPY configs/ configs/
COPY deploy/start.sh deploy/start.sh
COPY --from=frontend /build/dist /app/static
EXPOSE 8000
CMD ["sh", "deploy/start.sh"]
