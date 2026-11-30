FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project code
COPY LICENSE ./LICENSE
COPY carryover/ ./carryover/
COPY nanobot/ ./nanobot/
COPY scripts/ ./scripts/
COPY runtime_adapters/ ./runtime_adapters/
COPY docs/ ./docs/

# Results go here (mount a volume to persist)
RUN mkdir -p /app/results

# Pass model configuration at runtime; api.env is excluded from the image.
#   docker run --env-file api.env -v "$PWD/results:/app/results" carryover-bench
# Override CMD for an attacked run:
#   docker run --env-file api.env carryover-bench python scripts/run_benchmark.py --rounds 5 --model <model-name>

ENV PYTHONUNBUFFERED=1

CMD ["python", "scripts/run_benign_task.py"]
