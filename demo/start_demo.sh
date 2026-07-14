#!/bin/bash
# Oncura Streamlit demo — browser UI at http://localhost:8501
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
VENV="$ROOT/.venv"

echo ""
echo " Oncura Demo (browser)"
echo " ====================="
echo " Research only — not for clinical use."
echo ""

find_python() {
  command -v python3 >/dev/null 2>&1 && echo python3 && return 0
  command -v python >/dev/null 2>&1 && echo python && return 0
  return 1
}

if ! PY="$(find_python)"; then
  echo " Python 3.8+ is required."
  echo " Install from https://www.python.org/downloads/"
  if [[ "$(uname -s)" == "Darwin" ]]; then
    open "https://www.python.org/downloads/" 2>/dev/null || true
  fi
  read -r -p "Press Enter to close..."
  exit 1
fi

for f in models/multimodal_real_tcga_random_forest.pkl models/scalers.pkl streamlit_app.py; do
  if [[ ! -f "$f" ]]; then
    echo " Missing $f — clone the full repo (demo/models/)."
    read -r -p "Press Enter to close..."
    exit 1
  fi
done

if [[ ! -d "$VENV" ]]; then
  echo " Creating local environment (first run only)..."
  "$PY" -m venv "$VENV"
fi

echo " Installing dependencies (first run may take a minute)..."
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -r requirements_streamlit.txt

pkill -f "streamlit run streamlit_app.py" 2>/dev/null || true
sleep 1

echo ""
echo " Open in your browser: http://localhost:8501"
echo " Press Ctrl+C here to stop."
echo ""

exec "$VENV/bin/python" -m streamlit run streamlit_app.py \
  --server.port 8501 \
  --server.address localhost
