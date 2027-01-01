# Reproduction guide

Use the [source, records and checkpoints on Zenodo](https://doi.org/10.5281/zenodo.25853454) or the repository at the linked release commit. Extract the archives to one common root, retaining paths. The source ZIP is sufficient for the manuscript. The reproduction ZIP contains the logged outcomes, analysis, selected original records and shared training scripts. The two numbered weights archives provide the forty new model bundles, each containing the adapter, original dynamics, three fresh fits and any continuation fits. The prior-model archive is only needed for the secondary cohort comparison.

## Rebuild without retraining

Start in extension/v19. Python 3.13, NumPy and Matplotlib suffice for the analysis. The final command uses pdfLaTeX, BibTeX, Latin Modern and microtype.

    python analyze19.py
    python fixed19.py
    python audit19.py
    python make19.py
    python draw19.py
    bash build.sh

The numerical scripts work without a GPU, simulator or model download.

- [runs](runs) contains 40 summaries from the encoder grid and 10 from the direct models. Counts are mistakes within each of 800 episodes. Each episode supplied nine valid starts. The keys obs, roll_cut and roll designate the training inputs to the fresh transition. The same words in file names designate the encoder's joint training. The files also contain per-episode counts, positives, eigenvalues, effective rank, raw and whitened latent errors by horizon, and per-start Jacobian norms. The direct files store one common command baseline and both supervised alternatives.
- [secondary](secondary) contains fixed four-step head results and the two-cohort comparison. The earlier 800 starts used reset seeds 4900000 through 4900799. The new 800 used 7920000 through 7920799.
- [oned](oned) contains 40 per-model reports. [continuation](continuation) covers only the four original observed-input seeds. Each condition supplies 4,000 short cases and 4,000 independently sampled long cases per seed.
- [results](results) contains derived tables. Positive error reductions favor the second condition. The planning table uses learned minus random peak coverage. Cut refers to O-cut minus P-cut and full to O minus P. The interaction subtracts the detached contrast from the full one. The exploratory excess_interaction also subtracts the corresponding endpoint contrast. For diagnostics, positive change means the quantity decreased under feedback. The association table gives intervals for mean diagnostic changes. Correlations are descriptive.

The earlier mask, convolutional and one-dimensional supervised rows provide context. See [the original report](https://doi.org/10.5281/zenodo.25852456) for full provenance. Planning and FetchPush comparisons use archived trials with new paired contrasts.

## Environment and data

The following commands use Bash, start in extension/v19 and assume a fresh extraction. Allow about 14 GiB for the temporary frame and feature caches. PyTorch training used CPU on Apple silicon. DINOv2 inference used MPS. Floating-point arithmetic, eigenvectors and individual threshold decisions can depend on hardware and package versions. The strict historical checks target the archived CPU environment.

    root=$(cd ../.. && pwd)
    python -m pip install -r ../v13/requirements.txt
    python -m pip install transformers==4.51.3 safetensors==0.8.0
    python checks19.py
    cache=$(mktemp -d)
    frames=$(mktemp -d)
    vit=$(mktemp -d)
    features=$(mktemp -d)
    replay=$(mktemp -d)
    study=$PWD

Regenerate the original mixed-policy episodes. The new fits use only train and fit from this cache. The earlier test split is rendered for compatibility with the original feature extraction utility.

    for split in train fit test; do
      python ../v14/pixels14.py "$cache" mix "$split"
      python ../v15/frames15.py "$frames" "$cache" "$split"
    done
    rev=ed25f3a31f01632728cabb09d1542f84ab7b0056
    for f in config.json model.safetensors; do
      curl -fL "https://huggingface.co/facebook/dinov2-small/resolve/$rev/$f" -o "$vit/$f"
    done
    device=mps
    python ../v18/studies/vit_cache.py "$root" "$frames" "$vit" "$features" "$device"
    python ../v18/studies/project_vit.py "$features" ../v18/studies/dino/basis.npz
    python sample.py "$vit" "$replay/new.npz" "$device"

Download the pinned [DINOv2-S/14](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) weights separately as shown. Omit the final argument of project_vit.py to refit the fixed PCA on training patches. Keep the recorded basis to reproduce the supplied adapters. For CPU inference use device=cpu.

## Joint fits and tests

The training loop skips existing checkpoints. To train from scratch, point models to a new empty directory. The initial state, window generator and regularization generator use separate seeds. Refits reuse model-specific codes and common windows. Continuations have a reset optimizer and no updates to the encoder.

    models="$study/weights"
    # For a fresh fit, use models="$replay/weights" instead.
    for s in {10..19}; do
      for a in obs obs_cut roll_cut roll; do
        python fit19.py "$cache" "$features" "$models" "$s" "$a"
      done
    done
    python evaluate19.py "$cache" "$features" "$replay/new.npz" "$models" "$replay/runs"
    python evaluate19.py "$cache" "$features" "$replay/new.npz" "$models" "$replay/runs" --direct
    (cd ../v18/holdout && python sample.py "$vit" "$replay/prior.npz" "$device")
    python secondary19.py "$cache" "$features" "$replay/new.npz" "$replay/prior.npz" "$models" "$replay/secondary"

The secondary comparison verifies per-episode mistakes against archived logits. The direct classifiers train the adapter and a feedforward head. The command reference and the direct fit branch use only the 400 labeled episodes. The train branch uses only the 2,400 training episodes with additional contact labels. The direct classifiers operate on initial features and eight commands. The JEPA forecast probes get commands only through the predicted code.

## One-dimensional check

Each original model must reproduce the four archived counts before fitting the new transition. The first four pairs come from the preceding study. New runs add seeds 4 through 19. These commands repeat all twenty from scratch, including the continuation check.

    for s in {0..19}; do
      for a in observed roll; do
        python ../v18/studies/bridge1d.py "$root" "$a" "$s" --out "$replay/oned"
      done
    done
    for s in {0..3}; do
      python continue1d.py "$root" "$s" --out "$replay/continuation"
    done

To verify a complete replay, compare the recorded JSON counts and NumPy arrays. Then copy the four regenerated data folders into a separate clean extraction in place of their archived counterparts and run the rebuild commands. File compression and timestamps may differ.
