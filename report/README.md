# report/ — LaTeX source of the report

`report.tex` (IEEE conference template: `IEEEtran.cls`, `IEEEtran.bst`) and `literature.bib`.
Compile with `pdflatex report && bibtex report && pdflatex report && pdflatex report`.

`Images/` holds every figure of the report; each one is produced by a script:

| Figure | Script |
|---|---|
| `distance.png`, `traits.png` | `experiments/e18_report_figures.py` |
| `learning_curve.png` | `experiments/e21_learning_curve_figure.py` |
| `label_histograms.png` | `src/histogram_labels.py` |
| `*_correlation_matrix.png` | `src/correlation_analysis.py` |

The numbers in the text can be checked against the saved outputs with
`python check_report_numbers.py` (repository root).
