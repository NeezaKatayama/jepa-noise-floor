#!/bin/bash
set -e
cd "$(dirname "$0")"
compile(){ pdflatex -interaction=nonstopmode -halt-on-error main.tex >compile.log || { tail -16 compile.log; exit 1; }; }
compile
bibtex main
compile
compile
grep -E 'Warning|Overfull|undefined|Output written' main.log || true
