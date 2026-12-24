FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml Makefile run_floodgate.py run_usi.py ./
COPY shogi_ai/ ./shogi_ai/

RUN pip install --no-cache-dir numpy \
    && make build \
    && useradd -m -u 1000 shogi \
    && mkdir -p /app/games /app/weights \
    && chown -R shogi:shogi /app

USER shogi

ENV CSA_USER=sisaku1 \
    CSA_PASSWORD="floodgate-300-10F,change_me" \
    THREADS=4 \
    TT_MB=128 \
    NNUE_PATH="" \
    DELAY_MS=1500 \
    PYTHONUNBUFFERED=1

CMD ["sh", "-c", "exec python3 -u run_floodgate.py --user \"$CSA_USER\" --password \"$CSA_PASSWORD\" --eval fast --threads \"$THREADS\" --tt-mb \"$TT_MB\" --nnue-path \"$NNUE_PATH\" --games 0 --delay-ms \"$DELAY_MS\""]
