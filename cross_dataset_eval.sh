#!/usr/bin/env bash
set -euo pipefail

echo "[cross_dataset_eval] Preparing shared data"
python -m src.main prepare-data --emoji-mode preserve
echo "[cross_dataset_eval] Prompt portability ArSarcasm -> ArSarcasMoji"
python -m src.main run-prompt --dataset arbml/ArSarcasMoji --prompt-mode structured --output-name cross_dataset_arsarcasmoji
echo "[cross_dataset_eval] Prompt portability ArSarcasMoji -> ArSarcasm"
python -m src.main run-prompt --dataset iabufarha/ar_sarcasm --prompt-mode structured --output-name cross_dataset_arsarcasm

