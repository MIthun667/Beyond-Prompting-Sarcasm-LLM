#!/usr/bin/env bash
set -euo pipefail

echo "[qlora_train] Preparing data"
python -m src.main prepare-data --emoji-mode preserve
echo "[qlora_train] Training QLoRA/LoRA model"
python -m src.main train-peft --output-dir checkpoints/qwen2_5_2b_lora

