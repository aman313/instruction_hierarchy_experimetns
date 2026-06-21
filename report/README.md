# Attention-probe report (Stage 1 / interim)

Self-contained LaTeX report (`article` class) of the current attention-probe
findings on prompt injection (Qwen3-8B / SEP).

## Layout
- `main.tex` — top-level document; `\input`s the section files and the table
  snippets in `../assets/`.
- `sections/` — one `.tex` per section (intro, datasets, PVCC effect, stratified
  d-vs-ASR, Stage 1 probe, conclusions).
- `references.bib` — bibliography (SEP: Zverev et al., ICLR 2025; Rennervate:
  arXiv:2512.08417; Qwen3; SQuAD).
- `figures/` — local PDF/PNG copies of every figure (also in `../assets/`).

## Building

No TeX toolchain is installed in this environment, so the PDF was **not**
compiled here. With any standard TeX distribution (TeX Live / MiKTeX):

```bash
cd report
latexmk -pdf main.tex          # or: pdflatex main && bibtex main && pdflatex main x2
```

Figures resolve via `\graphicspath{{figures/}{../assets/}}` and tables via
`\input{../assets/tbl_*.tex}`, so the document compiles from this directory.

## Regenerating figures/tables

```bash
/home/ubuntu/.venv/bin/python ../assets/generate_assets.py
```
