#!/usr/bin/env bash
set -euo pipefail

echo "[structured_prompting] Running structured pragmatic prompting"
python -m src.main run-prompt --prompt-mode structured --emoji-mode preserve --output-name structured_prompt
echo "[structured_prompting] Running dialect-aware prompting"
python -m src.main run-prompt --prompt-mode dialect_aware --emoji-mode preserve --output-name dialect_prompt
echo "[structured_prompting] Running emoji-sensitive prompting"
python -m src.main run-prompt --prompt-mode emoji_sensitive --emoji-mode describe --output-name emoji_prompt

