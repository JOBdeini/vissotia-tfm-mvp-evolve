FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ASSISTANT_CORPUS_DIRECTORY=/app/data/public_sources

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
COPY data/public_sources ./data/public_sources
ARG INSTALL_CATBOOST=false
RUN if [ "$INSTALL_CATBOOST" = "true" ]; then \
      pip install --no-cache-dir '.[valoracion-experimental]'; \
    else \
      pip install --no-cache-dir .; \
    fi

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "vissotia_mvp.main:app", "--host", "0.0.0.0", "--port", "8000"]
