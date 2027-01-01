# Rollout Training and the Robustness of Contact Forecasts in JEPA Latent Space

[Paper](main.pdf) · [Zenodo v19](https://doi.org/10.5281/zenodo.25853454) · [Reproduction guide](GUIDE.md) · [Protocol](protocol.md) · [Secondary analyses](additional.md) · [Research record](research-record.md)

## Does the advantage survive a fresh transition?

We kept the same DINOv2-S/14 features, trained four adapters for each of ten new seeds on Push-T, and fitted three replacements per frozen adapter. The main comparison holds the gradient rule fixed. At the three intermediate inputs we block the gradient for both observed and predicted values. Both models keep gradients through the initial input and all targets. All comparisons below use a fresh transition trained on observed inputs.

| Gradient rule | Observed training | Prediction feedback | Forecast gain in points | Real final image gain | Difference of gains |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intermediate inputs detached | 31.89% | 29.13% | 2.76 [1.04, 4.57] | 2.24 [0.55, 3.88] | 0.52 [−1.07, 2.23] |
| Full gradients | 34.64% | 31.31% | 3.33 [1.78, 5.42] | 0.08 [−1.09, 1.45] | 3.25 [1.93, 4.68] |

The 95% intervals resample paired training seeds and whole test episodes. We used all 7,200 valid windows on 800 new starts. Training and readout data are shared with the previous study. Eight-step classifiers see only the forecast or only the actual final image. The event can be shorter than an interval, so the endpoint image can miss a contact. A separate test [carries a step-four classifier to step eight](results/fixed_contrasts.csv).

## What changed?

- [Latent forecasts](results/metrics.csv) improved at step eight even after whitening. Under detachment, whitened error fell from 0.405 to 0.194. The average largest singular value of the whitened transition Jacobian rose from 1.429 to 1.562. The data do not identify a unique mechanism.
- [Direct supervision](results/rgb.csv) from initial RGB features and commands gave 37.67% error with 3,600 labels and 28.18% with 21,600 labels. The command-only baseline gave 35.11%. We make no general ranking of methods.
- [One-dimensional pushing](results/oned.csv) used twenty seed pairs. At step twenty, the original 9.27-point advantage narrowed to 2.22 [1.24, 3.25] after replacement. The additional sixteen pairs alone gave 1.90 [0.87, 2.93]. The step-nine probe and standardization stayed fixed across test horizons.
- [Planning](results/planning.csv) and [FetchPush](results/fetch.csv) use prior trials. The mean peak coverage of both reported DINOv2 controllers was below random on the same starts. Neither achieved standard placement. In FetchPush, the estimated gain on actual states exceeded the forecast gain.

## Results and provenance

See [the full crossing](results/rgb.csv), [paired comparisons](results/rgb_contrasts.csv), [individual seeds](results/rgb_seeds.csv), [sensitivity checks](results/association.csv) and [old and new cohorts](results/cohorts.csv). The [protocol commit](https://github.com/NeezaKatayama/jepa-noise-floor/commit/db5d99502c53ba553ab3872921a5d40c6df5c7da) predates new RGB training and new test starts. Earlier work is preserved in [v18](../v18/README.md).
