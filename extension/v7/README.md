# Version 7 replication

Run from this directory with Python 3.13 and the packages in [../requirements.txt](../requirements.txt). Use a fresh extraction or keep an independent copy of the supplied results before regenerating them. The paper can be built with pdfLaTeX, microtype and BibTeX using `bash build.sh`.

## Recompute the reported results

    python stats.py
    python grouped.py
    python overview.py

The first command combines the 100 training logs in results with the one-step reference from ../information/paired.csv. Counts are mistakes out of 4,000. Differences are percentage points. The first three comparisons in differences.csv form the Holm family. The remaining comparisons are exploratory. The second command refits both expert readouts from saved features. Rates and differences in expert.csv are fractions. Test RMS is blank where the representation is in a different space. The last command generates Figure 1 from the two CSV analyses and the v6 transfer table.

## Train World B

    python launch.py
    python secondary.py

Run sequentially. Jobs skip existing results. To refit all arms, move results to a backup directory and create an empty results directory before launching. For one job use e.g. `python world.py roll-0`. The arm names one, direct, observed, roll, observedcut and stop denote the archived one-step JEPA, supervised classifier, observed-input training, unrolled training and detached variants of the last two. See design.md for the sequence of decisions. For the one-step reference, simulator inversion, posterior grid and independent synthetic Push-T transfer experiment see [the v6 protocol](../information/README.md). The earlier transfer features are available in the [v6 archive](https://doi.org/10.5281/zenodo.25832095).

## Regenerate expert features

Install the additional v6 transfer dependencies, h5py 3.16.0 and hdf5plugin 7.1.0. Provide the pinned official LeWM source and weights as in the v6 protocol. The following commands require about 60 GB of free space.

    curl -fL https://huggingface.co/datasets/quentinll/lewm-pusht/resolve/655cd446b9929369d7d406001da85c15d1457850/pusht_expert_train.h5.zst -o expert.h5.zst
    echo '7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318  expert.h5.zst' | shasum -a 256 -c -
    zstd -d expert.h5.zst
    PYTHONPATH="$PWD/../information/lewm-official" python expert.py expert.h5 ../information/weights.pt mps
    python grouped.py
    python overview.py

Use cpu in place of mps if needed. Hardware and numerical implementations can affect results. The archive contains derived features, without the raw videos or checkpoint. In expert.npz, I is the episode index, G the initial-state group, T the window start, S the split (0 calibration, 1 fitting, 2 test), D the maximum absolute replay discrepancy in each state coordinate up to the last target, Z the five frame codes, P the two forecast codes, A the standardized action blocks and Y the two reconstructed contact labels. The keys mean, sd and valid describe action preprocessing. Training-distribution examples may overlap checkpoint training. Splits apply to probe fitting only.

## Additional expert checks

    python restricted.py
    python robustness.py

The first command refits on the replay-accuracy subset. The second compares action normalization and 20 additional noise draws using cached forecasts in alternate.npy. Regenerate that file by running robustness.py with the same environment and the final two arguments of expert.py (weights path and device). The restricted and alternative-normalization analyses are post hoc.
