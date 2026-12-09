#!/bin/sh
# Rebuild the paper from the analysis files: numbers and tables, figures, then the PDF.
# Run from anywhere. Installs nothing; needs python3 (numpy, matplotlib) and latexmk.
set -e
here="$(cd "$(dirname "$0")/.." && pwd)"
cd "$here/scripts"
python3 make_numbers.py
python3 make_figures.py
cd "$here"
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
