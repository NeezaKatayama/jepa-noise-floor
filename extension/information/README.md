# Version 6 replication

Use Python 3.13 and the packages in ../requirements.txt. Run the following in extension/information in a separate copy. Scripts replace generated summaries.

    python summarize.py
    python readout.py
    python sensitivity.py
    python figure.py

The first command joins the archived World B results, the new control runs and the position and posterior estimates. The other commands use transfer.npz, containing projected features Z at times 0, 5, 10, 15 and 25, predicted codes P at 15 and 25, standardized action blocks A, contact labels Y and simulator seed identifiers I. There are 400 calibration, 800 probe and 800 test episodes, in that order. No model download is needed to refit the probes from these features. Rates in CSV files are fractions. Positive differences in lewm.csv mean that the rollout had higher balanced error. The rms field is a placeholder zero for the action-only and history inputs that do not live in the target feature space. The bootstrap intervals condition on fitted models. These analyses are exploratory.

## Regenerate World B

    python posterior.py
    python compare.py {0..19}
    python summarize.py

Use Bash brace expansion or pass seed indices explicitly. The benchmark reuses the v5 simulator, evaluation seeds and train/test split. estimate.py supplies the position fit. The posterior quadrature treats initial contact as the snapped component and truncates the grids. Its estimated minority probability and the measured error of the threshold decision are distinct. The constructive estimator provides the population inequality used in the paper.

## Regenerate the frozen-model features

This optional step needs transformers 4.51.3, huggingface-hub 0.34.4, tokenizers 0.21.4 and einops 0.8.2 in addition to the simulation dependencies. Use the [official modules](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac) and the [published weights](https://huggingface.co/quentinll/lewm-pusht/tree/22b330c28c27ead4bfd1888615af1340e3fe9052). The weights are not included.

    git clone https://github.com/lucas-maes/le-wm.git lewm-official
    git -C lewm-official checkout 8edfeb336732b5f3ce7b8b210d0ba370a09e2cac
    curl -fL https://huggingface.co/quentinll/lewm-pusht/resolve/22b330c28c27ead4bfd1888615af1340e3fe9052/weights.pt -o weights.pt
    PYTHONPATH="$PWD/lewm-official" python transfer.py weights.pt mps

Use cpu instead of mps when needed. The script checks the file digest and loads a weights-only state dictionary strictly. It relies on pixels.Task for the collision callback. Preprocessing and action calibration are documented in the paper. This evaluation uses gym-pusht and a custom collection policy. Scores may vary with hardware, physics library and precision. Repeat readout.py, sensitivity.py and figure.py after regeneration. To compile the manuscript, run bash ../v6/build.sh with pdfLaTeX, BibTeX and microtype available.
