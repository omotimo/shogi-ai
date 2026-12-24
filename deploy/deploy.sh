#!/usr/bin/env bash
set -euo pipefail

# Run this on the VPS (or via SSH) to safely update and restart between games.
APP_DIR="${APP_DIR:-/opt/shogi-ai}"
cd "$APP_DIR"

echo "==> Pulling latest code..."
git pull --ff-only

echo "==> Building native C engine..."
make build

echo "==> Running unit tests..."
make test

echo "==> Requesting graceful restart (finishes current game before restarting)..."
sudo systemctl restart shogi-floodgate
sudo systemctl status --no-pager shogi-floodgate
