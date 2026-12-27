# The Target Polish: paper and supplement (LaTeX sources)

Sources of the paper "The Target Polish: a two-stage outlier-resistant
non-negative factorization that preserves fast-HALS" and of its supplement,
as of 27 December 2026. Work in progress.

- `main.tex`: the paper.
- `supplement.tex`: the supplementary material.
- `main.bib`: the references of both.
- `orl_example.png`: Figure 1 of the paper.
- `REFERENCES.md`: what each reference is cited for, and how it was checked.

This folder is in the repository only. It is not part of the package
distributed on PyPI.

## The figure

`orl_example.png` is drawn by script 32 of `experiments/robust_polish/`
from the reduced ORL images stored there (credit: AT&T Laboratories
Cambridge):

    python 32_orl_faces.py /path/to/repo figure /path/to/paper/target-polish/orl_example.png

## Compiling

    pdflatex main && bibtex main && pdflatex main && pdflatex main
    pdflatex supplement && bibtex supplement && pdflatex supplement && pdflatex supplement

The tables are produced by the numbered scripts of
`experiments/robust_polish/`; Section S17 of the supplement lists them.
