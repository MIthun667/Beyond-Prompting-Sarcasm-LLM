#!/usr/bin/env bash
set -euo pipefail

echo "[run_all] Starting full pipeline"
bash baseline_prompting.sh
bash structured_prompting.sh
bash self_consistency.sh
bash uncertainty_eval.sh
echo "[run_all] Optional PEFT stage"
bash qlora_train.sh
bash cross_dataset_eval.sh
bash appendix_generate.sh
echo "[run_all] Pipeline completed"
