# Generated results

Run `make analyze` from the repository root to regenerate the paper and dashboard results. Scores and differences in CSV and JSON use fractions. Multiply by 100 to get percentages or percentage points.

## Paper experiments

| Artifact | Contents |
| --- | --- |
| `wine_nested_cv.csv` | Table 1 values for all representations, with the matched wider-k run |
| `wine_repeated_cv.json` | Both grids, partition summaries, selected k values and the paired bootstrap interval |
| `wine_paired_predictions.csv` | Paired correctness averaged over ten held-out predictions per wine and model |
| `multiple_features.json` | Training-CV search and fold SDs, selected models and held-out scores with intervals |
| `multiple_features_test_predictions.csv` | True digit and both predictions for each frozen test row |
| `figures/multiple_features_cv.png` | PCA dimension versus tuned training-CV error with fold SD bars |

The Wine repeat SD and Monte Carlo SE are based on ten pooled repeat scores. Its paired bootstrap uses one mean difference per wine. The Multiple Features test rows and tuning settings are fixed in the [protocol](../data/multiple_features_protocol.json).

## Wine dashboard

Recreate the original dashboard survey with `python -m src.analysis`. The fixed-k comparison uses a single five-fold partition. Its standard deviations are sample SDs over five folds.

| Artifact | Contents |
| --- | --- |
| `analysis.json` | Complete dashboard data, metadata, methods, and results |
| `model_comparison.csv` | Fixed-k dashboard comparison (all features; 2, 5, 10 PCs) |
| `fold_scores.csv` | Per-fold accuracy and train/test sizes for the fixed-k comparison |
| `cv_splits.json` | Exact 1-based sample identifiers in the five shared outer folds |
| `oof_predictions.csv` | Actual class and out-of-fold prediction for every sample/model |
| `class_metrics.csv` | Precision, recall, F1, and support from out-of-fold predictions |
| `knn_sensitivity.csv` | Descriptive fixed-k experiments for k = 1, 3, 5, 7, 9, 11 |
| `nested_cv.csv` | Outer-fold scores and independently selected inner-CV k values |
| `feature_summary.csv` | Descriptive chemical measurement statistics |
| `explained_variance.csv` | Full-data descriptive PCA variance ratios |
| `pca_loadings.csv` | Full-data PCA unit eigenvectors (rows); signs are arbitrary |
| `pca_projection.csv` | Full-data two-component projection and cultivar labels |
| `figures/` | Six dashboard charts, each in PNG and SVG format |

All classification scores use training-fold-only scaling and optional PCA. The
full-data PCA projection and loadings describe the observations and are not inputs
to model evaluation. Each out-of-fold prediction is made by a classifier that did
not train on that observation. The same five folds are reused across representations.

The baseline and five-component model both classify 173 of 178 out-of-fold observations correctly at k = 5. Their mean fold accuracies differ slightly because fold sizes are 36, 36, 36, 35 and 35.
