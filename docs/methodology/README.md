# Methodology report

`methodology_hu.tex`, `methodology_en.tex` and `methodology_ru.tex` describe the
methodological changes on the `fix/morl-reward-and-evaluation` branch in
Hungarian, English and Russian. They share `preamble.tex` and the figures in
`figures/`.

Rebuild (XeLaTeX, PT Serif/Sans/Mono fonts):

```bash
python docs/methodology/make_figures.py      # from the repository root, needs runs/ outputs
cd docs/methodology && latexmk -xelatex methodology_hu.tex methodology_en.tex methodology_ru.tex
```
