# Stage 1: build the React UI. Only the static files reach the final image.
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# Stage 2: the API, which also serves the UI.
FROM python:3.13-slim

# git is needed to clone the repositories being indexed.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY repopilot ./repopilot
RUN pip install --no-cache-dir .
COPY --from=web /web/dist ./web/dist

# Run as a non-root user; the model cache dir must exist so the Compose volume inherits ownership.
RUN useradd --create-home app \
    && mkdir -p /home/app/.cache/fastembed \
    && chown -R app:app /home/app/.cache
USER app
ENV FASTEMBED_CACHE_PATH=/home/app/.cache/fastembed \
    PYTHONUNBUFFERED=1

# Bake the embedding model into the image (~130 MB): a container that scaled to zero then
# answers its first request without downloading the model.
RUN python -c "from fastembed import TextEmbedding; from repopilot.config import Settings; \
TextEmbedding(Settings().embed_model)"

EXPOSE 8000
CMD ["uvicorn", "--factory", "repopilot.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
