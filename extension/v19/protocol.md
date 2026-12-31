# Follow-up protocol

The previous study and its 800-episode extension are known. This protocol fixes the new RGB tests before fitting new adapters or drawing new starts. It is a repository record, without independent registration. The one-dimensional extension uses the previously fixed training and count checks. Its remaining runs have been started.

## Primary comparison

Use seeds 10 through 19 on the same 2,400 mixed-policy Push-T training episodes and the same 400 fitting episodes as the original study. Keep DINOv2-S/14 and the training-only PCA frozen. Use 800 new mixed-policy starts numbered 7920000 to 7920799. Keep every valid eight-control window, including in any shortened episodes. Do not select seeds, fits, architectures or thresholds on this test. Use ordinary error, paired by training seed and episode. Keep the earlier estimates separate.

Fit all four combinations of observed vs prediction input and attached vs detached intermediate input during joint training. Detach only at steps 1 through 3, preserving the initial input, encoded targets and endpoint regularization. For each frozen adapter train all three fresh transitions (observed, detached prediction, prediction with temporal gradients). Use the original four-target 3,000-update schedules, four-control target holds, matching initialization, windows and regularization draws. Fit the same separate 8-control classifier for each cell.

Primary contrast: observed minus predicted input with the same intermediate stop-gradient on both sides, followed by fresh observed-input transition training. Also report the full-gradient comparison, remaining cells, actual-image contrasts and forecast minus actual-image reductions. For the two original full-gradient models continue their original transition from its last weights, with encoder frozen, optimizer reset and 3,000 more updates under its own rule. Compare this with the original models and scratch fits to assess optimization. Report the same observed-input continuation rule for both models as a further check.

## Diagnostics

Measure held-out 1-, 4- and 8-step latent squared error normalized by total training variance, the corresponding error with a training-covariance whitening transform, covariance entropy effective rank, and the leading singular value of the code-to-code Jacobian in raw and whitened coordinates. Use the first valid start of each episode for the local Jacobian, with the initial command fixed. Compare paired changes with changes in contact error across seeds, reporting descriptive correlations for the fresh observed-input column. These observations are exploratory. No equivalence claim or causal mediation claim follows from a small endpoint difference or a correlation.

Direct classifiers use initial RGB features and the same eight commands, with ten seeds, a learnable adapter and feedforward classifier. Compare fitting labels alone and additional supervised training on the dynamics training split. Include the archived command-only architecture refitted on fitting data. Use only initial images and commands for forecasts. Additional analyses are labeled separately.

For images use 10,000 paired percentile draws over seeds and episodes, conditional on training and fitting data. For one dimension extend to all 20 pre-existing seeds, with seed-level resampling. Retain the pilot subset separately. Disclose both signs and all inconclusive tests. Standard placement and FetchPush are previous experiments, with negative results retained. Use a neutral title unless there is evidence of a specific mechanism.
