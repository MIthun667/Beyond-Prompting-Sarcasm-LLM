#!/usr/bin/env bash
set -euo pipefail

echo "[appendix_generate] Preparing data statistics"
python -m src.main prepare-data --emoji-mode preserve
echo "[appendix_generate] Writing appendix files"
python -m src.main generate-appendix

