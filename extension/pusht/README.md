# World D follow-up

Use Python 3.13 with the dependencies in ../requirements.txt. From this directory run `python report.py` to regenerate summary.csv and changes.csv from dev.json, selection.json and test.json. All metrics in the CSV files use percentages or percentage points. JSON errors and balanced accuracy use proportions. The JSON files include per-episode error counts for paired uncertainty estimates.

For a complete rerun use `bash reproduce.sh` in a fresh copy. The generator requires the repository root modules, including train.py. Generated tensors and model checkpoints stay local. fit.py skips existing completed training jobs. Run each method and seed in its own process if desired. Complete every fit before validation. The paired design uses a separate random generator for SIGReg projections, so minibatch schedules match between methods. The 140-episode and 560-episode runs use nested data. Both sizes retain the same fixed probe fitting, validation and test episodes. The original v3 probe/test episodes are excluded.

Validation chooses the lowest mean noisy error across five seeds separately per method. No test-based tuning. The test set is shared across seeds. For each paired contrast report.py jointly resamples the five seed indices and 200 test episode indices with replacement (20,000 draws) and computes the 2.5th and 97.5th percentiles. Intervals condition on the fitted selection, training pool and probe data. These are exploratory estimates without multiplicity adjustment. Negative differences indicate lower error.

The experiment tests simulated contact decoding. It does not evaluate robotic control, large pretrained models, training to convergence or transfer to real imagery.
