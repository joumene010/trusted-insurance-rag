FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY data ./data

# Run as a non-root user.
RUN useradd --create-home app && mkdir -p /app/audit && chown app /app/audit
USER app

ENV PYTHONPATH=/app/src
EXPOSE 8000
CMD ["uvicorn", "trusted_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
