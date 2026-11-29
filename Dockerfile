# Production Dockerfile for Kathmandu Valley Traffic Forecasting System
FROM python:3.13-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv package manager
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

# Copy dependency specifications
COPY pyproject.toml uv.lock requirements.txt ./

# Install dependencies into virtual environment
RUN uv sync --frozen --no-dev

# Copy structured project directories
COPY data/ ./data/
COPY src/ ./src/
COPY app/ ./app/
COPY models/ ./models/
COPY artifacts/ ./artifacts/

# Execute end-to-end training pipeline inside image
RUN uv run python src/train.py

EXPOSE 8000 8501

CMD ["uv", "run", "streamlit", "run", "app/ui.py", "--server.port=8501", "--server.address=0.0.0.0"]
