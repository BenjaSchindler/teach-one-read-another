#!/usr/bin/env bash
# Builds the arXiv source package of the article: main.tex, main.bbl and the four figures it uses.
# Run from o49/paper-neon after a full build (latexmk -pdf main.tex), so that main.bbl is current.
# It compiles the package alone to check that it is complete, then writes arxiv-source.tar.gz.
# Uploading it is the author's act; this script sends nothing anywhere.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf arxiv && mkdir -p arxiv/figures
cp main.tex main.bbl arxiv/
for f in $(grep -o 'figures/[A-Za-z0-9_]*\.pdf' main.tex | sort -u); do cp "$f" arxiv/figures/; done
( cd arxiv
  for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null; done
  if grep -q "undefined" main.log; then echo "undefined references in the package"; exit 1; fi
  grep "Output written" main.log
  rm -f main.aux main.log main.out main.pdf )
tar czf arxiv-source.tar.gz -C arxiv main.tex main.bbl figures
ls -l arxiv-source.tar.gz
