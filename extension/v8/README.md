# Contact forecasting study

The manuscript source and the experiments are in extension/v8. Run the commands below from that directory, preserving the two parent directories. Use Python 3.13 with the CPU versions of torch 2.16.0, numpy 2.2.4, scipy 1.16.0 and matplotlib 3.10.1. Numerical variation across platforms can affect counts.

## Verify the tables and figure

    python analyze.py
    python tables.py
    bash build.sh

The first command reads 60 new and 80 archived per-seed JSON files and reference.csv. It checks the archived one-step and unrolled nine-step counts and asserts that long-run label counts agree. It writes counts.csv (errors or positive labels out of 4,000 per seed), summary.csv, paired.csv and figures/horizons.pdf. RMS values are calibration residual root mean squares per coordinate. Sign tests in paired.csv are descriptive and unadjusted. The second command rebuilds the paired tables. The final command needs pdfLaTeX, BibTeX, Latin Modern and microtype. The manuscript contains manually transcribed rounded results.

## Retrain

Run in a separate extraction. Save the supplied results before starting. The launcher skips completed JSON files.

    mv results supplied
    mkdir results
    python launch.py
    cp supplied/{observed,observedcut,stop,direct}-*.json results/
    python analyze.py
    python tables.py

For one job run e.g. python experiment.py supervised 0. The three arms are supervised (recurrent classifier), one and roll (ten-step unrolled). The original one-step trainer is in ../../train.py. Inputs, labels and actions are produced by ../../env.py. Each run uses training seed 10+s and evaluation seeds 90000+s (nine steps) and 190000+s (twenty steps). Evaluation uses rows 8000 through 11999 for testing. Fixed transfers the original head. Refit uses rows 4000 through 7999 of the longer episodes at the indicated horizon. ISO adds a calibrated Gaussian to the true terminal code and fits a separate readout. No future frame is used in any forecast.

## Other conditions

Reference counts are from [the archived comparison](https://doi.org/10.5281/zenodo.25832603), file extension/v7/counts.csv. The feedforward, observed-input and gradient-cut controls are included for context. To regenerate them from this directory with a results directory present, run the following in Bash.

    python controls.py direct-{0..19} observed-{0..19} observedcut-{0..19} stop-{0..19}

The resulting JSON files contain the errors for the corresponding reference.csv columns. The current runs use roll and one from experiment.py. No robot or image-model data are needed.
Run python check_controls.py after regenerating the four controls to compare them with the table.
