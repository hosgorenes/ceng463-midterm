#!/usr/bin/env bash
# Executes notebooks in dependency order, then compiles the LaTeX report.
set -euo pipefail
cd "$(dirname "$0")"
for nb in Q1_data_leakage Q2_classification Q3_regression Q4_trees_ensembles Q5_model_selection; do
  echo ">> running notebooks/${nb}.ipynb"
  start=$(date +%s)
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "notebooks/${nb}.ipynb"
  echo "   finished in $(( $(date +%s) - start )) s"
done
if command -v latexmk >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then
  (cd report && latexmk -pdf -interaction=nonstopmode main.tex)
elif command -v pdflatex >/dev/null 2>&1 && command -v bibtex8 >/dev/null 2>&1; then
  echo ">> compiling report with bibtex8"
  (cd report && pdflatex -interaction=nonstopmode main.tex >/dev/null && \
    bibtex8 main && \
    pdflatex -interaction=nonstopmode main.tex >/dev/null && \
    pdflatex -interaction=nonstopmode main.tex >/dev/null)
elif command -v latexmk >/dev/null 2>&1; then
  (cd report && latexmk -pdf -interaction=nonstopmode main.tex)
else
  echo "TeX compiler not found: compile report/main.tex with a full TeX Live or Overleaf."
fi
