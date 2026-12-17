# Railway / Production Dockerfile for CampusAI
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# Install system build dependencies cleanly
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep image lightweight and avoid CUDA bloat
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source files
COPY . .

# Pre-download NLTK corpora, all-MiniLM-L6-v2 weights, and build initial FAQ embeddings
RUN python app.py --init-db && python app.py --download-models

EXPOSE 5000

# Single Gunicorn worker with 4 threads avoids duplicating model weights in RAM
# and prevents SQLite write lock contention
CMD ["sh", "-c", "gunicorn -w 1 --threads 4 --timeout 120 -b 0.0.0.0:${PORT:-5000} 'app:create_app()'"]
