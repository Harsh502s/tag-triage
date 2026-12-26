FROM python:3.12-slim
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY src src
# Model files: set MODEL_URL (base URL holding model.onnx, tokenizer.json, serving.json),
# or mount a local directory at /app/artifacts/serving.
RUN useradd --create-home app && mkdir -p artifacts/serving && chown -R app artifacts
USER app
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn tagtriage.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
