FROM python:3.13-slim AS builder

WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src/ ./src/
# Install the package and all dependencies pinned in uv.lock into /app/.venv
RUN uv sync --frozen --no-dev

FROM python:3.13-slim

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY src/ ./src/
COPY images/ ./images/

# Activate the virtual environment
ENV PATH="/app/.venv/bin:$PATH"

# Only inputs and outputs are mounted at runtime
VOLUME ["/app/inputs", "/app/outputs"]

CMD ["python", "-c", "from bed_occupancy_prediction.main import main; import os; main(input_fn=os.environ['INPUT_FN'], scenario=os.environ['SCENARIO'], number_of_days=int(os.environ['NUMBER_OF_DAYS']), language=os.environ['LANGUAGE'])"]
