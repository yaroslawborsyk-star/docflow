FROM python:3.12-slim
RUN pip install --no-cache-dir uv==0.14.0
WORKDIR /app
# HOME: the entrypoint may switch to a user that has no home directory in the image.
ENV UV_NO_CACHE=1 PATH="/app/.venv/bin:$PATH" PREFECT_HOME=/app/var/prefect HOME=/tmp

# Dependencies in their own layer: code changes do not reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY data ./data
RUN uv sync --frozen --no-dev

# Bake the OCR models in, so the container needs no download at run time.
# Reading one scan downloads them; the host is a third party, so a failure gets two more tries.
RUN for try in 1 2 3; do \
      python -c "from pathlib import Path; from docflow.reader import load; load(Path('data/samples/doc_022.jpg'), Path('models'))" \
        && exit 0; \
      sleep 15; \
    done; exit 1

# Starts as root only to fix the owner of the mounted folders, then drops privileges.
RUN useradd --uid 1000 app && mkdir -p inbox var reports
COPY docker-entrypoint.sh ./
ENTRYPOINT ["sh", "/app/docker-entrypoint.sh"]
CMD ["watch"]
