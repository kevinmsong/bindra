#!/usr/bin/env bash
# Render the checked publication layout and its Mermaid structural companion.
# Python is the layout source so the SVG/PDF/600-dpi rasters share exact geometry.
# Set BINDRA_PYTHON when using a different environment.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${BINDRA_PYTHON:-}" ]]; then
  PYTHON="$BINDRA_PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
elif [[ -f "$ROOT/.venv/Scripts/python.exe" ]]; then
  PYTHON="$ROOT/.venv/Scripts/python.exe"
else
  PYTHON=python
fi
"$PYTHON" "$ROOT/scripts/render_architecture.py" "$@"
