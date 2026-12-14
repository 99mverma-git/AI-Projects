# Small, reproducible image for the API.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# Install dependencies first: this layer is cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data/policies ./data/policies
COPY evals ./evals

EXPOSE 8000
# Build the vector index on start-up (fast for a few documents), then serve.
CMD ["sh", "-c", "python -m app.rag && uvicorn app.api:app --host 0.0.0.0 --port 8000"]
