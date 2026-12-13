# How PCA dimension affects tuned k-NN error on Wine and handwritten digits

William Zhang, Pranav Gupta, and Viren Bankapur (Open Team 20)  
[Preliminary video presentation](https://youtu.be/HR-JUWmf9BA)

## Abstract

How does the number of principal components affect k-nearest neighbours (k-NN) classification error when we tune the neighbour count separately for each representation? On 178 wines, mean error across ten repeats of nested cross-validation rises from 3.65% with all 13 features to 15.56% with one component. Six or seven components give the lowest observed error (2.92%), but the mean reduction of 0.73 percentage points is smaller than its standard deviation across repeats (1.45 points). On UCI Multiple Features, training cross-validation selects 64 components from 649 inputs. On 400 held-out digits, this model makes 11 errors (2.75%) and the baseline makes 10 (2.50%). The paired 95% interval for the difference runs from -0.92 to +1.38 percentage points. Thus, the observed errors are close, but the comparison does not establish equivalence.

## Introduction

Principal component analysis (PCA) changes which observations are near one another by restricting Euclidean distances to the variation retained in the projection. Removing redundant or noisy variation can preserve class neighbourhoods with fewer coordinates, while dropping a low-variance direction that separates classes can increase error.

Since the best neighbourhood size can change with the projection, we tune *k* separately for each component count *r* and for the baseline on all standardised inputs. Using the same folds for every choice lets us compare representations without forcing one model to use a neighbour count chosen for another. Wine lets us examine every *r* from 1 to 13, while Multiple Features lets us test a dimension chosen on training data.

## Related work

Goldberger et al. [1] compared two-component PCA with supervised projections using 1-NN on Wine. Fournier and Aloise [2] varied the projection dimension and tuned *k* on image datasets, including MNIST, with an original-feature baseline. Jain et al. [3] tuned k-NN on individual Multiple Features blocks and also evaluated combinations of classifiers across blocks. We apply PCA to the joint feature vector and evaluate each dimension against the same tuned all-feature baseline. Following Varma and Simon [4], we use separate data for tuning and evaluation.

<!-- pagebreak -->

## Data

**Wine.** We use the scikit-learn copy of UCI Wine, which contains 178 wines from three cultivars with 59, 71 and 48 observations per class. The inputs are 13 chemical measurements per wine, with no missing values. [5]

**Multiple Features.** Six files describe the same 2,000 handwritten digits, with 200 examples per class [6]. We join each digit's Fourier coefficients (76), profile correlations (216), Karhunen–Loève coefficients (64), pixel averages (240), Zernike moments (47) and morphological features (6) into a single row of 649 measurements. The files identify corresponding digits across blocks but provide no writer IDs.

## Methods

**Matched pipelines.** We estimate scaling parameters on each training fold and use them to standardise that fold and its validation data. The baseline uses all standardised inputs with uniform-weight Euclidean k-NN. For the PCA pipelines, we fit a full singular value decomposition of the standardised training data and pass the first *r* component scores to the same classifier without whitening. All pipelines use the same splits and search odd *k* from 1 to 25, with ties in validation accuracy going to the smaller *k*.

With all directions retained, PCA is an orthogonal change of basis and preserves Euclidean distances. Thus, the full-dimensional PCA pipeline serves as an implementation check. Dropping a component removes its contribution to every squared distance, which can change the ordering of neighbours even after standardisation.

**Wine evaluation.** We run ten repeats of stratified five-fold outer cross-validation (CV) with seed 42. Each outer training set has a stratified five-fold inner split shared across models (seeds 43–92). For each *r* from 1 to 13 and for the baseline, we select *k* on the inner folds, refit on the outer training set and predict the outer validation fold.

Within each repeat we pool the 178 held-out predictions, giving each wine equal weight, and subtract PCA error from baseline error to measure the paired reduction. We compute the mean and sample standard deviation (SD) across the ten complete repeats. The Monte Carlo standard error (MC SE) of the mean equals the repeat SD divided by the square root of ten.

For the paired interval, we average each wine's correctness over its ten held-out predictions under each model and subtract baseline correctness from six-component correctness. We draw 10,000 samples of 178 wines with replacement, keeping each pair together, and take the 2.5th and 97.5th percentiles of the resampled mean differences. We test sensitivity to the neighbour grid by extending it to odd *k* through 49 on the same partitions.

**Multiple Features evaluation.** Before fitting, we freeze an 80/20 split of individual digits stratified by class (seed 42), with 160 training and 40 test examples per class. On the 1,600 training rows, we use the same stratified five-fold split (seed 42) to tune *k* for the baseline and choose both *r* and *k* for PCA. We consider 1, 2, 4, 8, 16, 32, 64, 128, 256 and 512 components, breaking ties by smaller *r* and then smaller *k*. We fit one full basis per training fold, use its first *r* directions for each candidate and check predictions at *r* = 649 against the baseline.

After training CV selects both configurations, we refit on all 1,600 training rows and evaluate each model once on the same 400 test digits. We report 95% Wilson intervals for the test error of each model [7]. For the paired PCA-minus-baseline difference, we compute one-sided 97.5% Clopper–Pearson upper limits on each directional discordance rate [8]. The negative of the limit for baseline-only errors and the limit for PCA-only errors bound the difference, with at least 95% joint coverage under a pooled binomial model.

<!-- pagebreak -->

## Results

### Wine

*Table 1. Wine error across ten repeats of nested CV. Each repeat pools one prediction per wine across five outer folds. Paired reduction is baseline error minus PCA error, so positive values favour PCA. All columns after error use percentage points (pp).*

| Model | Error (%) | Repeat SD | MC SE | Paired reduction | Paired SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 3.65 | 1.03 | 0.33 | 0.00 | 0.00 |
| 1 PC | 15.56 | 1.50 | 0.47 | -11.91 | 1.42 |
| 2 PCs | 4.04 | 1.05 | 0.33 | -0.39 | 1.85 |
| 3 PCs | 3.82 | 0.74 | 0.23 | -0.17 | 1.57 |
| 4 PCs | 4.04 | 0.91 | 0.29 | -0.39 | 1.68 |
| 5 PCs | 3.82 | 0.64 | 0.20 | -0.17 | 1.35 |
| 6 PCs | 2.92 | 0.74 | 0.23 | +0.73 | 1.45 |
| 7 PCs | 2.92 | 0.69 | 0.22 | +0.73 | 1.45 |
| 8 PCs | 3.48 | 0.91 | 0.29 | +0.17 | 1.27 |
| 9 PCs | 3.60 | 0.85 | 0.27 | +0.06 | 1.11 |
| 10 PCs | 3.76 | 1.03 | 0.32 | -0.11 | 1.52 |
| 11 PCs | 3.54 | 0.65 | 0.21 | +0.11 | 0.95 |
| 12 PCs | 3.76 | 0.75 | 0.24 | -0.11 | 0.95 |
| 13 PCs | 3.65 | 1.03 | 0.33 | 0.00 | 0.00 |

One component raises error by 11.91 pp, well above the paired repeat SD of 1.42 pp. Six and seven components give the largest mean reduction, 0.73 pp, or about one fewer mistake per repeat. For both, the paired SD of 1.45 pp is almost twice the mean reduction. With six components, the difference ranges from four more mistakes than the baseline to five fewer, depending on the split.

The pointwise 95% paired bootstrap interval for the six-component reduction (+0.11 to +1.52 pp) excludes zero even though the direction of the difference changes across repeats. The bootstrap varies the mix of wines while holding their predictions fixed, whereas the repeat SD measures how much the result changes when we repartition the same wines and refit the models.

**Sensitivity to the neighbour count.** The baseline selects the original upper limit, *k* = 25, in 6 of 50 fits. With the wider grid, 9 of 50 baseline fits choose *k* above 25, and mean baseline error stays at 3.65% (repeat SD 0.93 pp). Six and seven components give 2.98% and 2.81% error (repeat SDs 0.75 and 0.79 pp), and their gains of 0.67 and 0.84 pp fall within paired SDs of 1.26 and 1.36 pp. One component is the only setting whose gap exceeds one paired repeat SD on either grid. With all 13 components, PCA reproduces the baseline's selected neighbour counts and predictions on every split of both grids.

<!-- pagebreak -->

### Multiple Features

Training CV selects 64 components for PCA, and both models select seven neighbours in separate searches. PCA makes 25 validation errors and the baseline makes 26 out of 1,600, a reduction of 0.06 pp against a paired fold SD of 0.46 pp. In Figure 1, error exceeds the baseline by more than one paired fold SD at 1, 2, 4 and 8 components. From 16 through 512 components, the gaps fall within one paired fold SD. All 649 components reproduce the baseline predictions for every training fold and candidate *k*.

![Multiple Features training CV error after tuning k separately at each dimension. Bars show one SD across five folds. The dashed line and band show the 649-feature baseline and its fold SD. Training CV selects 64 components. Both axes use log scales.](../results/figures/multiple_features_cv.png)

*Table 2. Multiple Features error on 1,600 training digits and 400 held-out digits. Parentheses give the training CV fold SD in pp. Brackets give 95% Wilson intervals for each test error rate.*

| Model | Dimensions | *k* | CV error (%) | Test error (%) |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 649 | 7 | 1.63 (0.71) | 2.50 [1.36, 4.54] |
| PCA | 64 | 7 | 1.56 (0.63) | 2.75 [1.54, 4.86] |

On the test set, both models classify 389 digits correctly and miss the same ten. Only the baseline gets the remaining digit right, so PCA makes one extra error (11 versus 10). The paired difference in test error, PCA minus baseline, is +0.25 pp. Its conservative 95% interval spans zero (-0.92 to +1.38 pp), leaving room for either a gain or a loss.

## Discussion

The Wine estimates describe fixed dimensions on outer folds, and the Multiple Features test evaluates a dimension selected from training data. The 64-component digit model uses about one tenth of the original dimensions for neighbour search, though fitting PCA and projecting new digits still require all six feature blocks.

<!-- pagebreak -->

## Limitations

**Wine.** The 50 outer folds share training data and reuse the same 178 wines, so we cannot treat their errors as independent [9]. Repeat SD and MC SE describe partition noise for these wines. We explored Wine before this study and chose six components after inspecting the grid. The bootstrap omits uncertainty from model selection and refitting, so the apparent gain remains exploratory.

**Multiple Features.** We split individual digits without grouping by writer, so the same writer may appear in both sets. The intervals assume independent test digits, and the result may not reflect performance on new writers.

**Equivalence.** We did not specify an acceptable error difference in advance. Thus, “similar” describes the observed rates, and the digit interval spanning zero does not establish equivalence.

## Conclusion

With *k* tuned separately, one component raises CV error on both datasets. Relative to all features, six or seven components yield about one fewer Wine error per repeat, while 64 components yield one extra error on 400 test digits. Thus, PCA reduces the search dimension with no consistent advantage in error.

## Reproducibility

The [Wine](../src/wine_study.py) and [Multiple Features](../src/multiple_features.py) scripts use [pinned dependencies](../requirements.txt) and export [scores and predictions](../results/README.md). The [digit protocol](../data/multiple_features_protocol.json) fixes the test rows, grids and seeds. The original [Wine script](https://github.com/Wyzard1004/wine/blob/f578b6c692dde5ccacc90348d92944d300a3e477/scripts/build_baseline.py) and [baseline results](https://github.com/Wyzard1004/wine/blob/f578b6c692dde5ccacc90348d92944d300a3e477/baseline.txt) are public.

## Author contributions and acknowledgements {.unnumbered}

Pranav Gupta prepared the data and implemented scaling and PCA. Viren Bankapur implemented k-NN and ran validation. William Zhang evaluated the results, prepared the figures and coordinated the report.

We thank the reviewer for feedback and UCI for the data. We used OpenAI Codex to help write code, verify results, draft the paper, prepare slides and edit the video.

## References {.unnumbered}

1. Goldberger, J., Roweis, S., Hinton, G. and Salakhutdinov, R. (2004). Neighbourhood components analysis. *Advances in Neural Information Processing Systems* 17. [Paper](https://proceedings.neurips.cc/paper_files/paper/2004/file/42fe880812925e520249e808937738d2-Paper.pdf)
2. Fournier, Q. and Aloise, D. (2019). Empirical comparison between autoencoders and traditional dimensionality reduction methods. *IEEE AIKE*, 211–214. [Paper](https://arxiv.org/pdf/2103.04874)
3. Jain, A. K., Duin, R. P. W. and Mao, J. (2000). Statistical pattern recognition: a review. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 22(1), 4–37. [DOI](https://doi.org/10.1109/34.824819)
4. Varma, S. and Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics* 7, 91. [DOI](https://doi.org/10.1186/1471-2105-7-91)
5. Aeberhard, S. and Forina, M. (1992). *Wine*. UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C5PC7J)
6. Duin, R. (1998). *Multiple Features*. UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C5HC70)
7. Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association* 22(158), 209–212. [DOI](https://doi.org/10.1080/01621459.1927.10502953)
8. Clopper, C. J. and Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika* 26(4), 404–413. [DOI](https://doi.org/10.1093/biomet/26.4.404)
9. Bates, S., Hastie, T. and Tibshirani, R. (2024). Cross-validation: what does it estimate and how well does it do it? *Journal of the American Statistical Association* 119(546), 1434–1445. [DOI](https://doi.org/10.1080/01621459.2023.2197686)
