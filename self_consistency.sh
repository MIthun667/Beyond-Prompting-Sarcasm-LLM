#!/usr/bin/env bash
set -euo pipefail

echo "[self_consistency] Running K=3"
python -m src.main run-self-consistency --k 3 --output-name self_consistency_k3
echo "[self_consistency] Running K=5"
python -m src.main run-self-consistency --k 5 --output-name self_consistency_k5
echo "[self_consistency] Running K=10"
python -m src.main run-self-consistency --k 10 --output-name self_consistency_k10

