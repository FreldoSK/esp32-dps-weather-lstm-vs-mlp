# Book chapter: Embedded Long-Horizon Forecasting of Environmental Variables

LaTeX source of the chapter for *Advanced Computing Applications* (single column, single spacing, 10 pt;
Springer `svproc` class, same structure as the previous project `IoT_Based_Solar_Power_Forecasting...zip`).

```
main.tex                      preamble, title, authors, \input of the sections
references.bib                32 references, all 2023-2026, journals indexed in Scopus/WoS (+ AAAI proceedings), DOIs from Crossref
spmpsci_unsrt.bst, svproc.cls Springer style files
templates/Abstract.tex
templates/Introduction.tex
templates/RelatedWorks.tex
templates/MethodologyandMaterials.tex   datasets, models, DPS / anchored DPS / re-basing, MAE-RMSE-R2, energy model
templates/EmbeddedImplementation.tex    ESP32-S3 node, bit-exact TFLM port, on-chip measurements, live run
templates/Results.tex                   accuracy (RMSE, R2), messages, node, energy, latency/memory, best architecture
templates/Discussion.tex                when does a network pay off, cost, limitations
templates/Conclusion.tex
templates/tab_accuracy.tex              GENERATED (make_chapter_figures.py) from out/accuracy/*.json
templates/figures/*.pdf               GENERATED (make_chapter_figures.py)
```

Build: `sh build.sh` (pdflatex -> bibtex -> pdflatex x2) or `latexmk -pdf main.tex`. Overleaf: upload the folder, main file `main.tex`.

Regenerate numbers and figures (repo root):

```
$env:DPS_DATASET="solete"; .venv\Scripts\python accuracy_metrics.py     # also jena, nrel -> out/accuracy/<ds>_1h.json
.venv\Scripts\python make_chapter_figures.py --trace                       # figures + templates/tab_accuracy.tex
```

Note: the RMSE/R² table (tab_accuracy.tex) was computed from the models trained on the office PC (CPU; SOLETE and Jena
5 seeds, NREL 3 seeds), the DPS/energy tables come from the home-PC runs (5 seeds). MAE values can differ slightly
between the two sets of models; the conclusions do not.

AR-X is intentionally not mentioned anywhere in the chapter (persistence / send-on-delta is the only baseline).
