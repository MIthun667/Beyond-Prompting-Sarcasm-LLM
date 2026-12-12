#!/usr/bin/env bash
set -euo pipefail

echo "[proposed_method] Preparing datasets"
python -m src.main prepare-data --emoji-mode preserve

echo "[proposed_method] Original text with structured prompting"
python -m src.main run-prompt --prompt-mode structured --emoji-mode preserve --output-name proposed_original

echo "[proposed_method] Emoji removed"
python -m src.main run-prompt --prompt-mode structured --emoji-mode remove --output-name proposed_emoji_removed

echo "[proposed_method] Emoji normalized"
python -m src.main run-prompt --prompt-mode structured --emoji-mode describe --output-name proposed_emoji_normalized

echo "[proposed_method] Dialect-aware prompting"
python -m src.main run-prompt --prompt-mode dialect_aware --emoji-mode preserve --output-name proposed_dialect_aware

echo "[proposed_method] Combined structured prompting with self-consistency"
python -m src.main run-self-consistency --prompt-mode structured --emoji-mode preserve --k 5 --output-name proposed_combined_sc

echo "[proposed_method] Generating appendix artifacts"
python -m src.main generate-appendix
