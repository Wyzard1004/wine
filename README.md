# Wine / in perspective

How does PCA dimension affect classification error when the neighbour count is tuned? The [five-page paper](docs/report.pdf) compares k-nearest neighbours (k-NN) with and without PCA on UCI Wine and Multiple Features. The interactive Wine dashboard shows the initial fixed-k exploration.

![Wine research dashboard showing model comparisons and the PCA projection](docs/dashboard-preview.png)

## View the dashboard

No installation, API key, or internet connection is needed to view the committed results. From the repository root:

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

Open **http://localhost:8000/dashboard/**. Serve the whole repository so the dashboard can load `results/analysis.json`, download the data, and open the paper. Opening the HTML directly with `file://` will block its data request in most browsers.

The dashboard includes model comparisons, a neighbour-count sensitivity view, an interactive PCA projection, explained variance, out-of-fold confusion matrices, and a searchable data explorer. Everything runs locally in the browser.

## Main finding

| Dataset | All-feature error | Reduced PCA error | Evaluation |
| :--- | ---: | ---: | :--- |
| Wine | 3.65% (13 features) | 2.92% (6 or 7 PCs) | Ten repeats of matched nested CV |
| Multiple Features | 2.50% (649 features) | 2.75% (64 PCs) | Shared stratified 400-digit test set |

On Wine, one component raises error to 15.56%, while six or seven components reduce mean error by 0.73 percentage points. The paired SD across ten complete repeats is 1.45 points. The 50 outer folds reuse the same wines, so their errors are dependent.

On Multiple Features, PCA makes one extra error on 400 test digits. The paired 95% interval for PCA minus baseline runs from −0.92 to +1.38 percentage points. We set no tolerance in advance, so the comparison cannot establish equivalence. The data lack writer IDs, and test error may not reflect performance on new writers.

## Reproduce the project

Dependencies are pinned in `requirements.txt`. The workflow tests Python 3.10. The final experiments were run on Python 3.12 with the same pins.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.analysis
python -m src.wine_study
python -m src.multiple_features
python -m pytest -q
```

`src.analysis` regenerates the dashboard data. The Wine study reproduces the original nested-CV grid and runs the wider grid on the same folds. The Multiple Features study uses the local UCI archive and [frozen protocol](data/multiple_features_protocol.json) to reproduce training selection and the one-shot test comparison. All three runs work offline after dependency installation. `make analyze` runs all three experiments.

## What is included

| Location | Contents |
| :--- | :--- |
| [Dashboard](dashboard/index.html) | Static HTML, CSS, and JavaScript; responsive and usable offline through a local server |
| [Complete paper](docs/report.md) | Research question, methods, measured results, interpretation, limitations, and references |
| [Formatted paper](docs/report.html) · [PDF](docs/report.pdf) | Browser and print editions of the complete paper |
| [Presentation slides](docs/pca-knn-video-slides.pptx) | Six slides with timed speaker notes for the team presentation |
| [Early draft](docs/early_draft.md) | Acquired data, size and shape, working baseline, and feasibility assessment |
| [Paper outline](docs/paper_outline.md) | Section-by-section outline required by the draft guidelines |
| [Wine study](src/wine_study.py) · [Multiple Features study](src/multiple_features.py) | Final paper experiments |
| [Dashboard analysis](src/analysis.py) | Wine data preparation, fixed-k comparison, exploratory sensitivity and figures |
| [Data](data/) | Both datasets, provenance and frozen digit test membership |
| [Results](results/) | Dashboard JSON, model comparison tables, fold-level outputs, predictions, and figures |
| [Tests](tests/) | Data integrity, evaluation, preprocessing, and exported-result checks |

## Evaluation choices

- The paper compares tuned classifiers on matched splits, with standardisation and PCA fitted using each training fold. The [Wine Table 1 CSV](results/wine_nested_cv.csv) contains both k grids and all 14 representations. The [Multiple Features summary](results/multiple_features.json) contains the full training search and scores for the two test procedures.
- The dashboard uses one shared five-fold partition and fixed k = 5 for its main display. Its PCA projection and variance summaries describe the complete Wine dataset.

## Data source and licence

Both UCI datasets are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribution, archive details and preprocessing are documented in the [data README](data/README.md).

## Browser checks

Node.js 18 or newer is needed only for the optional browser checks:

```bash
npm ci
npx playwright install chromium
npm run test:dashboard
```

The check starts a temporary local server and tests results against the exported JSON, sensitivity controls, all confusion matrices, class toggles, keyboard tooltips, filtering and pagination, report/download links, mobile containment, and the missing-data error state. It saves desktop and mobile screenshots in the ignored `test-results/` directory. Set `DASHBOARD_URL` to test an already running server, or `CHROMIUM_EXECUTABLE_PATH` to use an existing Chromium installation.

GitHub Actions reproduces the scientific results and runs the browser checks on each push and pull request. After regeneration, `python3 scripts/check_reproducibility.py` compares the data and numerical results to the committed reference with a tolerance of 1e-10, allowing a different Python patch version.

The paper's source is `docs/report.md`. To refresh its formatted HTML after editing:

```bash
python -m pip install -r requirements-docs.txt
python scripts/render_report.py
```

To rebuild the five-page PDF, install Pandoc and Tectonic and extract `neurips_2026.sty` from the [official NeurIPS 2026 paper kit](https://neurips.cc/Conferences/2026/CallForPapers). Run:

```bash
python scripts/render_report.py --pdf --neurips-style /path/to/neurips_2026.sty
```
