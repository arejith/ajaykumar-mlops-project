FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8000

WORKDIR /app

# Install serving dependencies only
COPY requirements-serving.txt .

RUN pip install --no-cache-dir -r requirements-serving.txt

# Copy application files
COPY src/ ./src/
COPY serve/ ./serve/
COPY configs/ ./configs/

# Copy exported champion model
COPY models/serving/ ./models/serving/

# Create a non-root user
RUN useradd --create-home appuser

USER appuser

EXPOSE 8000

CMD ["sh", "-c", "exec python -m uvicorn serve.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
