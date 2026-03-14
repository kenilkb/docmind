#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# DocMind — Idempotent One-Click Installer
#
# Safe to run any number of times, from any state.
# Creates venv only when missing, installs deps only when
# requirements.txt changes, checks Ollama, then launches UI.
# ──────────────────────────────────────────────────────────────
set -euo pipefail

G='\033[0;32m' B='\033[0;34m' Y='\033[1;33m' R='\033[0;31m' N='\033[0m'
header() { echo -e "\n${B}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${N}"; }

header
echo -e "${G}  🧠  DocMind — One-Click Setup${N}"
header
echo ""

# ── 1. Python check ──────────────────────────────────────────
PYTHON=""
for p in python3.11 python3.12 python3; do
    if command -v "$p" &>/dev/null; then PYTHON="$p"; break; fi
done

if [ -z "$PYTHON" ]; then
    echo -e "${R}[ERROR] Python 3 not found. Install Python 3.11+ first.${N}"
    exit 1
fi
echo -e "✔  Python: $($PYTHON --version)"

# ── 2. Virtual environment (idempotent) ──────────────────────
if [ ! -d "venv" ]; then
    echo -e "${Y}Creating virtual environment…${N}"
    $PYTHON -m venv venv
else
    echo -e "✔  Virtual environment exists"
fi
# shellcheck disable=SC1091
source venv/bin/activate

# ── 3. Dependencies (idempotent via hash check) ─────────────
REQ_HASH=$(md5sum requirements.txt 2>/dev/null | awk '{print $1}')
INSTALLED_HASH=""
[ -f "venv/.req_hash" ] && INSTALLED_HASH=$(cat venv/.req_hash)

if [ "$REQ_HASH" != "$INSTALLED_HASH" ]; then
    echo -e "\n${Y}Installing dependencies…${N}"
    pip install --upgrade pip -q
    pip install -r requirements.txt -q
    echo "$REQ_HASH" > venv/.req_hash
else
    echo -e "✔  Dependencies up to date"
fi

# ── 4. Ollama check (use what's already available) ───────────
echo ""
if command -v ollama &>/dev/null; then
    echo -e "✔  Ollama installed"

    # Detect locally available models
    MODELS=$(ollama list 2>/dev/null | tail -n +2 | awk '{print $1}' | head -10)
    if [ -n "$MODELS" ]; then
        echo -e "✔  Available local models:"
        echo "$MODELS" | while read -r m; do echo -e "     • ${G}${m}${N}"; done
        FIRST_MODEL=$(echo "$MODELS" | head -1)
        echo -e "\n   Default model: ${G}${FIRST_MODEL}${N}"
        echo -e "   Change from the sidebar in the UI."
    else
        echo -e "${Y}[INFO] No Ollama models found locally.${N}"
        echo -e "${Y}       Pull one: ollama pull llama3${N}"
        echo -e "${Y}       The app will prompt you in the UI.${N}"
    fi
else
    echo -e "${Y}[INFO] Ollama not installed. Local LLM won't work.${N}"
    echo -e "${Y}       Install: curl -fsSL https://ollama.ai/install.sh | sh${N}"
    echo -e "${Y}       Then:    ollama pull llama3${N}"
    echo -e "${Y}       The app will still work — use Cloud (OpenAI) mode instead.${N}"
fi

# ── 5. Launch ────────────────────────────────────────────────
header
echo -e "${G}  ✅  All systems ready. Launching DocMind…${N}"
header
echo -e "  Open your browser at ${B}http://localhost:8502${N}"
echo -e "  Press ${Y}Ctrl+C${N} to stop.\n"

streamlit run ui/app.py \
    --server.headless true \
    --server.port 8502 \
    --browser.gatherUsageStats false
