#!/usr/bin/env bash
set -euo pipefail

echo "[baseline_prompting] Preparing data"
python -m src.main prepare-data --emoji-mode preserve
echo "[baseline_prompting] Running zero-shot direct prompting"
python -m src.main run-prompt --prompt-mode zero_shot --emoji-mode preserve --output-name baseline_zero_shot
echo "[baseline_prompting] Running few-shot direct prompting"
python -m src.main run-prompt --prompt-mode few_shot --emoji-mode preserve --output-name baseline_few_shot
echo "[baseline_prompting] Running zero-shot CoT prompting"
python -m src.main run-prompt --prompt-mode cot_zero_shot --emoji-mode preserve --output-name baseline_cot_zero_shot
echo "[baseline_prompting] Running few-shot CoT prompting"
python -m src.main run-prompt --prompt-mode cot_few_shot --emoji-mode preserve --output-name baseline_cot_few_shot

