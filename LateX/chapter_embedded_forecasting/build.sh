#!/bin/sh
# pdflatex -> bibtex -> pdflatex x2
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode main >/dev/null && bibtex main >/dev/null && pdflatex -interaction=nonstopmode main >/dev/null && pdflatex -interaction=nonstopmode main >/dev/null
grep -a "Output written" main.log
