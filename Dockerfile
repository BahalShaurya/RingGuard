FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# libgomp1: OpenMP runtime needed by the xgboost wheel
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml ./
COPY src ./src
COPY app ./app
RUN useradd --create-home ringguard \
    && mkdir -p data models reports \
    && chown -R ringguard /app
USER ringguard

EXPOSE 8000 8501
# Default: the API. docker-compose.yml also runs the pipeline and the dashboard from this image.
CMD ["python", "-m", "uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
