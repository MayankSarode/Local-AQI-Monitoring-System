FROM python:3.12-slim

WORKDIR /app

# Required by LightGBM on slim Debian images
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

# Single worker so APScheduler does not run duplicate hourly jobs;
# exec form ensures graceful shutdown of FastAPI lifespan hooks.
CMD ["sh", "-c", "python -m app.ml.train --horizon 24 && uvicorn app.main:app --host 0.0.0.0 --port 8000"]