FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY curriculum_pipeline.py .
COPY config.yaml .

# Create data and output directories
RUN mkdir -p /app/data /app/output

# Run pipeline
CMD ["python", "curriculum_pipeline.py", "--config", "config.yaml"]