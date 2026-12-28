#!/bin/sh
# builds one document (main or supplement), main first; stops at the first real error
f="${1:-main}"
for k in 1 2 3; do
  pdflatex -interaction=nonstopmode -halt-on-error "$f" > "build_$f.txt" || { grep -n "^!" -A4 "build_$f.txt" | head -12; exit 1; }
  [ "$k" = 1 ] && bibtex "$f" > "bib_$f.txt"
done
grep -E "Output written|undefined|Overfull|multiply" "build_$f.txt" | head -20
grep -i "error\|warning--" "bib_$f.txt" | head -5
