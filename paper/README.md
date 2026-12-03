# Paper

- `SculptAttention.pdf`: full document (Part I main paper, Part II extended material)
- `SculptAttention_Main.pdf`: Part I only
- `SculptAttention_Extended.pdf`: Part II (extended)

Sources are in `src/` (`shared/` holds the common preamble, main body and appendix; the bibliography is inside each wrapper file).

Build (from `paper/src/`):

    tectonic SculptAttention.tex
    tectonic SculptAttention_Main.tex
    tectonic SculptAttention_Extended.tex

or `latexmk -pdf SculptAttention.tex` (and likewise for the other two). Run twice with latexmk/pdflatex if cross-references are unresolved.
