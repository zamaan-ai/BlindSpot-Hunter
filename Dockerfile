FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgeos-dev \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md app_streamlit.py ./
COPY src ./src
COPY data ./data
COPY tests ./tests

RUN pip install --no-cache-dir -e ".[dev]"

EXPOSE 8501

CMD ["python", "-m", "blindspot_hunter.cli", "run-all"]
