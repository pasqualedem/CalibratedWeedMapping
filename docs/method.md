# Method

## The decision

A segmentation network gives every pixel *i* a weed probability *p_i*. The sprayer does not act on
pixels: the image is cut into **regions** *r* (SLIC superpixels of a fixed ground area,
`calweed/spraying/regions.py`), and region *r* is treated iff its mean weed probability reaches a
threshold:

    treat r  iff  p_r = mean_{i in r} p_i >= t

If treating a unit of area costs *c* and leaving a unit of weed area untreated costs *ℓ*, treating
pays off when the expected loss it avoids exceeds its cost, *p ℓ ≥ c*, i.e. when the probability of
weed reaches the **cost ratio** *t\* = c / ℓ* (cost-sensitive decision theory, Elkan 2001). Configs
and reports measure costs in units of *ℓ*, so the cost ratio is simply written *c*
(`costs: [0.02, 0.05, 0.10]`). This threshold needs no labelled data, but it is only right if the
probabilities are **calibrated at the level the decision is made**:

    E[ f_r | p_r = q ] = q          f_r = W_r / A_r, the true weed fraction of region r

Calibrated pixels do not imply calibrated regions (a region averages correlated pixels), so the
region level is measured directly.

## What is measured

| quantity | definition | code |
|---|---|---|
| pixel ECE | expected calibration error of pixel weed probabilities, equal-mass bins, from a fine histogram so it can be pooled and bootstrapped over images | `metrics/calibration_error.py` (`PixelHistogram`, `ece_from_histogram`) |
| region ECE | same, with confidence *p_r* and target *f_r*, one point per region; the paper weights each region by its area *A_r* (`BenchmarkRun.region_ece(..., weighted=True)`), the empirical version of region calibration *E[W_r \| p_r = q] / E[A_r \| p_r = q] = q*; area-weighted, the ECE is never below \|offset\| | `metrics/calibration_error.py` (`ece_equal_mass`) |
| offset | area-weighted mean *p_r* minus prevalence: over- (+) or under- (−) estimation of weed | `analysis/benchmark_run.py` |
| TP, FP, FN | weed area treated, weed-free area treated, weed area missed, pooled over images. Areas in pixels, kept as floats: PhenoBench labels are class fractions, so a weed area need not be a whole number (`BenchmarkRun` derives the counts from the stored regions, not from `decisions.csv`, where runs before 18/12/2026 truncated them) | `spraying/decision.py` (`decisions`) |
| net benefit | NB(t) = TP/N − FP/N · t/(1−t): treated weed per unit of field, wasted herbicide charged at the cost ratio | `spraying/decision.py` (`net_benefit`) |
| threshold regret | max_t NB_c(t) − NB_c(c): net benefit lost by spraying at the cost ratio instead of at the best threshold (found with test labels). ~0 for a calibrated map | `spraying/decision.py` (`threshold_regret`) |
| tuned threshold | the grid threshold with the highest NB_c on *n* labelled images (label budget). Neighbouring thresholds tie whenever no region of those images has a map value between them, which is common with few images, and the tie rule matters on other images: `nearest` to the cost ratio (default and the paper's headline: tuning leaves *t = c* only as far as the labels ask), `lowest`, `middle`, `highest`. The pipeline records all four (column `tie` of `results.csv`); `calweed.analysis.load_label_budget(run, tie)` keeps one | `spraying/decision.py` (`tune_threshold`, `TIE_RULES`) |
| segmentation accuracy | IoU per class and mIoU of the argmax prediction | `metrics/segmentation.py` |

Reports divide NB, regret, ECE and offset by the prevalence π, so they read as "% of what a perfect
map would achieve". Intervals are 95% percentile bootstraps over **images** (2000 resamples);
differences between two arms are bootstrapped paired (`metrics/bootstrap.py`).

## Calibrators

All are fitted the same way (`calibration/calibrators.py`): logits computed once with the network
in eval mode, upsampled to label resolution, mean pixel NLL minimised with L-BFGS from the identity.

| name | map | parameters |
|---|---|---|
| `temperature` | z / T | 1 |
| `bias` | z + b (a label-shift correction) | C |
| `matrix` | W z + b | C² + C |
| `dirichlet` | W log softmax(z) + b, ODIR penalty chosen by cross-validation over images | C² + C |

## Protocol

| dataset | GSD | train / calibration / test | crop |
|---|---|---|---|
| WeedMap | ~1 cm/px | fields 000, 002, 004 / field 001 / field 003 | sugar beet |
| PhenoBench | 1 mm/px, resampled to 1 cm/px | train minus a 15% holdout / the holdout / val | sugar beet |
| WeedsGalore | 2.5 mm/px | train / val / test | maize |

Region size 0.12847 m² of ground (a ~36 cm square) unless a sweep says otherwise; cost ratios
0.02, 0.05, 0.10, 0.20 (label budget: 0.02, 0.05, 0.10); a threshold grid of 17 values from 0.01 to 0.50. Models: SegFormer-B0, MobileNetV4-Conv-S and DINOv3 ViT-B/16 (same all-MLP head, same recipe), each trained with cross-entropy,
and with focal loss γ = 1 and 2 (`calweed.models.FocalLoss`), which are deliberately miscalibrated.
