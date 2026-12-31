#!/bin/bash
set -eu
cd "$(dirname "$0")"
python analyze.py
python make_tables.py
python figure.py
cd paper
for pass in 1 2 3; do
    pdflatex -interaction=nonstopmode -halt-on-error main.tex >compile.log || { tail -40 compile.log; exit 1; }
done
grep -E 'Overfull|undefined|Warning|Output written' main.log || true
