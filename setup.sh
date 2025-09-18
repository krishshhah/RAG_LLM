#!/usr/bin/env bash
set -euo pipefail

echo "==> Checking Python..."
if command -v python3 >/dev/null 2>&1; then
  PYBIN=python3
else
  echo "Python 3 not found. On macOS: brew install python"
  exit 1
fi
echo "Using: $($PYBIN -V)"

echo "==> Creating virtual environment (.venv)..."
[ -d .venv ] || $PYBIN -m venv .venv

echo "==> Activating venv..."
# shellcheck disable=SC1091
source .venv/bin/activate

echo "==> Upgrading pip tooling..."
python -m pip install -U pip setuptools wheel

echo "==> Installing Python dependencies..."
pip install -r requirements.txt

echo "==> Checking torch..."
python - <<'PY'
try:
    import torch
    print("torch installed ✅")
except Exception:
    raise SystemExit("torch missing, run: pip install torch --index-url https://download.pytorch.org/whl/cpu")
PY

# Create .env if missing
if [ ! -f .env ]; then
  cat > .env <<EOF
# Environment for RAG_LLM
TOKENIZERS_PARALLELISM=false
EOF
  echo "Wrote .env (no TogetherAI key needed, using Ollama)."
fi

cat <<'DONE'
============================================================
Setup complete 🎉

Next steps:
1) Start Ollama (install from https://ollama.com if missing).
   Example: ollama pull qwen2.5:3b-instruct

2) Create the setup once:
   chmod +x setup.sh
   ./setup.sh

3) Activate the venv whenever you work:
   source .venv/bin/activate

4) Run your app:
   python build_index.py
   python serve.py

5) Alternatively, run step 2-4 together with:
   bash run.txt

6) (Optional) IF new files are added to data/:
    REBUILD = True in build_index.py
    Then re-run python build_index.py

============================================================
DONE
