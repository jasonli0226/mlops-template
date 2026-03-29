# services/validation/Dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy validation code
COPY validation.py .
COPY expectations/ ./expectations/

# Default command
CMD ["python", "validation.py", "--data-path", "/app/data/raw/telco_churn.csv"]
