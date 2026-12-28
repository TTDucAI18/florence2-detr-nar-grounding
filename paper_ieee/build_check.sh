#!/usr/bin/env bash
set -euo pipefail

# Build and verify paper_ieee/main.tex (IEEEtran 2-column bundle)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if ! command -v pdflatex >/dev/null 2>&1; then
    echo "[ERROR] pdflatex not found in PATH."
    echo "Install TeXLive (e.g., sudo apt-get install -y texlive-latex-base texlive-latex-extra texlive-publishers texlive-fonts-recommended texlive-bibtex-extra)"
    exit 1
fi

if ! command -v bibtex >/dev/null 2>&1; then
    echo "[ERROR] bibtex not found in PATH."
    exit 1
fi

if ! kpsewhich IEEEtran.cls >/dev/null 2>&1; then
    echo "[ERROR] IEEEtran.cls not found by kpsewhich. Install texlive-publishers."
    exit 1
fi

echo "=== Pass 1: pdflatex ==="
pdflatex -interaction=nonstopmode -halt-on-error main.tex

echo "=== BibTeX ==="
bibtex main

echo "=== Pass 2: pdflatex ==="
pdflatex -interaction=nonstopmode -halt-on-error main.tex

echo "=== Pass 3: pdflatex ==="
pdflatex -interaction=nonstopmode -halt-on-error main.tex

echo "=== Checking logs for undefined references / citations ==="
if grep -E "LaTeX Warning: (Reference|Citation) .* undefined|There were undefined references|There were multiply-defined labels" main.log; then
    echo "[FAIL] Undefined or multiply-defined references/citations detected in main.log"
    exit 1
fi

echo "=== Checking for unfilled M2A placeholders ==="
if grep -n "TODO_M2A" main.tex; then
    echo "[WARN] Unfilled TODO_M2A placeholders remain in main.tex"
fi

if command -v pdfinfo >/dev/null 2>&1; then
    PAGES=$(pdfinfo main.pdf | awk '/^Pages:/ {print $2}')
    echo "=== Compiled Page Count: ${PAGES} ==="
    if [ "${PAGES}" -gt 6 ]; then
        echo "[FAIL] Page count (${PAGES}) exceeds 6-page IEEE ICIP/ICME/IJCNN limit!"
        exit 1
    fi
else
    echo "[INFO] pdfinfo not installed; skipping automated page count check."
fi

echo "[PASS] paper_ieee/main.pdf built cleanly."
