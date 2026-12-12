#!/usr/bin/env bash
set -euo pipefail

echo "[uncertainty_eval] Running structured prompt for calibration/selective prediction"
python -m src.main run-prompt --prompt-mode structured --emoji-mode preserve --output-name uncertainty_eval
echo "[uncertainty_eval] Generating appendix materials"
python -m src.main generate-appendix

