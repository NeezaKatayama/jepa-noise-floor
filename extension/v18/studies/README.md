# Follow-up experiments

Use a fresh extraction of the reproduction ZIP or a clean checkout. All commands below start in extension/v18/studies. The parent [guide](../README.md) covers the original records. Commands can overwrite derived tables and training outputs. Preserve the originals for comparison.

## Verify the published records

These commands use NumPy and the bundled records. No model download, simulator or accelerator is needed.

    python outcomes.py
    python secondary.py
    python summarize.py
    python loss_summary.py
    python verify.py

- [outcomes.py](outcomes.py) reads four pairs of original and replacement counts in oned, plus 20 DINOv2 logs in dino. Each Push-T confusion record contains missed contacts, false alarms and positive windows for 400 episodes in that order. Seed 0 of observed training also includes the fixed action classifier. A reduction is observed minus unrolled in percentage points. The last row of dinostats.csv subtracts the final-image reduction from the forecast reduction.
- [endpoints.py](endpoints.py) fits final-image probes on the existing geometric and matched convolutional encoders. [verify.py](verify.py) checks the recorded intervals from the per-episode mistakes in endpoint_cases.npz and compares the label and command counts across experiments. Random draws for this follow-up differ from those for the five-pair interval in Table 1.
- [secondary.py](secondary.py) compares initial and peak overlap in planning and recomputes balanced error from confusion counts in fetchruns. Its resampling pairs seeds and episodes and recomputes class denominators for each draw. The 50 starts are reused. Planning files record initial overlap, peak overlap and success per start.
- [summarize.py](summarize.py) reads the restart diagnostics in cases. [loss_summary.py](loss_summary.py) uses trial for the loss ablation. Both use the second 200 episodes of the fitting set. The first 200 fit the heads. Metrics include the full eight-control error, one-control error, their difference, consistent correctness over all eight restarts and the fraction satisfying the sufficient condition. All are percentages or point differences.

## Preparation for model replay

Use Python 3.13 and [requirements.txt](../../v13/requirements.txt). The recorded training used CPU on Apple silicon. Transformer inference used MPS. Feature extraction, eigenvectors and threshold decisions can change across hardware and packages. The FetchPush generation step additionally used gymnasium-robotics 1.4.3 and MuJoCo 3.3.7. The transformer step used transformers 4.51.3 and safetensors 0.8.0. Raw frames and transformer weights are external to the bundle.

    root=$(cd ../../.. && pwd)
    python -m pip install -r "$root/extension/v13/requirements.txt"

The one-dimensional pilot regenerates each original model and checks all four pre-replacement counts against archived results.

    for s in 0 1 2 3; do
      for arm in observed roll; do
        python bridge1d.py "$root" "$arm" "$s"
      done
    done
    python outcomes.py

Generate mixed-policy images and geometry with the shared simulator. Allow at least 12 GiB of scratch space for this and the transformer cache. Retain the shell variables during the following steps.

    geom=$(mktemp -d)
    ref=$(mktemp -d)
    frames=$(mktemp -d)
    features=$(mktemp -d)
    for split in train fit test; do
      python ../../v14/vision.py "$geom" data "$split"
      python ../../v14/pixels14.py "$ref" mix "$split"
      python ../../v15/frames15.py "$frames" "$ref" "$split"
    done
    python endpoints.py "$root" "$frames" "$ref" "$geom"
    python reset_pilot.py "$root" "$frames" "$ref"
    python probe_trial.py "$root" "$frames" "$ref" --out trial
    python summarize.py
    python loss_summary.py

The original mask and RGB weights used here are supplied. See the [matched study](https://doi.org/10.5281/zenodo.25839699) to retrain them.

## DINOv2 visual model

Download config.json and model.safetensors from the pinned [DINOv2-S/14 revision](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056). The following commands use a temporary folder and retain the full image. The PCA transform in dino/basis.npz is the recorded training-only basis. To replay the supplied adapters with this exact basis on a compatible machine, pass this file as the second argument of project_vit.py. Omitting that argument fits the basis anew.

    python -m pip install transformers==4.51.3 safetensors==0.8.0
    vit=$(mktemp -d)
    rev=ed25f3a31f01632728cabb09d1542f84ab7b0056
    for f in config.json model.safetensors; do
      curl -fL "https://huggingface.co/facebook/dinov2-small/resolve/$rev/$f" -o "$vit/$f"
    done
    device=mps
    python vit_cache.py "$root" "$frames" "$vit" "$features" "$device"
    python project_vit.py "$features" dino/basis.npz
    python recheck_dino.py "$ref" "$features"

For CPU feature extraction, set device=cpu. The last command refits all three readouts from each archived checkpoint and requires the original per-episode decisions. To train the adapters again in a separate folder and rerun the two planners, use the following commands. The planning script skips existing records. For recorded adapters use dino in place of replay_dino. To aggregate a new run with outcomes.py and secondary.py, use a separate working copy with new results in dino and planning.

    for s in {0..9}; do
      for arm in observed roll; do
        python train_vit.py "$root" "$ref" "$features" replay_dino "$arm" "$s"
      done
    done
    python plan_vit.py "$root" "$ref" "$vit" "$features" replay_dino replay_planning "$device"

## State-based transfer and external reference

The eight runs of fetch_data.py are optional when using the saved states. They require a separately compatible installation of gymnasium-robotics and MuJoCo. Neither is imported by train_fetch.py. The 16 commands after the approach are sampled independently of observations.

    for i in {0..7}; do
      python fetch_data.py "fetch/raw-$i.npz" "$((400*i))" "$((400*i+400))"
    done
    python train_fetch.py "$root" fetch fetchruns {0..9}
    python secondary.py
    python expert_compare.py "$root"

The last command uses the archived LeWorldModel predictions, features, actions, contact labels and splits in extension/v7/expert.npz. The [original expert protocol](https://github.com/NeezaKatayama/jepa-noise-floor/tree/b183cf648479323513dfeb6869525e3bbb2e0881/extension/v7) describes full regeneration from external weights and demonstrations. The compact predictor fits a 192-to-16 encoder and residual dynamics using the last three codes and three blocks of five two-dimensional actions. Losses use the first and third future blocks because those future frames were archived. Only the compact predictor is newly trained. There is no assurance of disjoint data for the external model's pretraining.
