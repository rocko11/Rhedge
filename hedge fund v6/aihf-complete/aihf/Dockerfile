# Backend image for `aihf serve`. The static frontend does not need this —
# only a deployment that talks to a real data vendor does.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY mandates ./mandates
RUN pip install --no-cache-dir ".[live]"

# Never run as root, and never bake a key into the image: FINANCIAL_DATASETS_API_KEY
# and AIHF_TOKEN come from the host's environment at runtime.
RUN useradd --create-home --uid 10001 desk
USER desk

EXPOSE 8420
ENV PORT=8420

# serve() refuses a public bind without AIHF_TOKEN, so a misconfigured deploy
# fails loudly at startup rather than serving your vendor quota to the world.
CMD ["sh", "-c", "aihf serve --host 0.0.0.0 --port ${PORT} --no-browser --mandates /app/mandates"]
