# Robustness of Contact Prediction in JEPA Latent Space Beyond the Training Horizon

[Paper](main.pdf) · [Zenodo v15](https://doi.org/10.5281/zenodo.25839699) · [Study plan and follow-up](protocol15.md)

The main comparison uses a 74,136-parameter encoder on three versions of the same 96 by 96 Push-T frames. Native RGB uses the full pixel grid. Averaged RGB removes within-cell detail. Mask maps encode three visible objects using the renderer palette. Each has ten pairs of seeds. The engineered encoder used in the gap analysis has explicit geometric features and five seed pairs. The smaller RGB and engineered models serve as separate controls across policies.

## Outputs

- [Forecasts](forecasts15.csv) gives error, balanced error, miss and false-alarm rates, prevalence, covariance effective rank and fitting positives. The primary comparison is refit. The equal setting changes the contact loss to equal class weight. The additional original and white settings retain the original transition or whiten the codes before transition replacement.
- [Gap probes](probes15.csv) reports held-out linear and nonlinear R-squared alongside the contact error after projection and refitting. Each random row is the mean over three subspaces. The effective rank column always refers to the original training codes.
- [Standard placement](native15.csv) reports peak coverage in percent and threshold counts for each set of 50 starts. Every model uses the same starts. [Near-target choices](near15.csv) gives mean peak and final coverage, the percentage of starts exceeding 95% at any control and the percentage above it at control eight. The adapted setting is a post hoc refit of the scoring function on a separate collection of nearby states.
- [Paired contrasts](intervals15.csv) reports first minus second with exploratory 95% percentile intervals. Forecast reductions are observed minus unrolled. Differences in reductions compare those reductions across inputs. Names containing minus otherwise specify the subtraction. Fixed command-only models have one training run. The resampling unit for their uncertainty is the start or episode.
- [Raw outcomes](v15runs) contains per-episode false negatives, false positives and positives in that order. Each test episode has nine windows. The gap files contain per-episode sums of squared errors and total sums of squares. The two placement banks contain initial states, commands and all nine coverages including the initial value. Options 0 through 15 are ranked. Index 16 holds the pusher still. The score files include all 16 scores, with logits for the contact objective. No ground-truth outcome is an input to the network at selection time.

## Directory structure and software

Use the repository root or unpack the Zenodo archives into **one common directory**, retaining the paths. The PDF source archive can be built alone. The reproduction archive includes the analysis, outcomes, selected shared routines in extension/v14 and their dependencies at the root. The prior archive supplies the old checkpoints and logs needed for direct verification. The rgb, blur and masks archives each contain 20 checkpoints in extension/v15/weights15. The raw frame arrays are regenerated locally. The repository and archives use the same paths.

Run the following from extension/v15. The recorded experiments used Python 3.13 on CPU. Changes in libraries, platform, floating-point kernels or simulator versions can affect exact replay. The small analysis path needs only NumPy, Matplotlib and a LaTeX installation with pdfLaTeX and BibTeX. The simulator audit also needs the dependencies in requirements.txt.

    python -m pip install -r requirements.txt
    python summarize15.py
    python report15.py
    python overview15.py
    bash build.sh
    python audit15.py

The audit checks parameter counts, equivalent convolutions, the deterministic candidate design, six complete initial states, model weights and exact agreement of prior readout counts. Use python audit15.py --full to replay all 425 starts with all 17 options. Rebuilding the paper uses the generated tables. Random subspace controls, bootstrap seeds and outcome checks are in the scripts.

## Regeneration

Use a clean working copy to regenerate outcomes. The following commands use Bash. The three cache paths must be distinct. Full-resolution image arrays occupy approximately 4.2 GiB. Allow additional space for the original images, masks and weights. To use the supplied weights copy the files as shown. To retrain all 60 networks, omit the copy and use an empty work directory. Training skips an existing checkpoint. The legacy readout and projection checks use the archived encoders, which are also available in the preceding release.

    work=$(mktemp -d)
    base=$(mktemp -d)
    geom=$(mktemp -d)
    mkdir -p v15runs
    cp weights15/*.pt "$work/"
    for split in train fit test; do
      python ../v14/vision.py "$geom" data "$split"
      for policy in mix open; do
        python ../v14/pixels14.py "$base" "$policy" "$split"
      done
      python ../v14/openmask14.py "$base" "$split"
      python frames15.py "$work" "$base" "$split"
    done
    python support15.py "$base"
    python matched15.py "$work" "$base" {0..9}
    for view in rgb blur masks; do
      for origin in observed roll; do
        for s in {0..9}; do
          python eval15.py "$work" "$base" "$view" "$origin" "$s"
        done
        python native15.py "$work" "$base" "$view" "$origin" {0..9}
      done
    done

The legacy and near-goal programs skip already completed output files. For a fresh run, move the supplied v15runs directory aside and create a new v15runs directory **before** starting the regeneration above. The gap study imports the archived whitened and single-direction forecast counts and recomputes all probe fits and four-direction interventions.

    for view in mix open mask maskopen; do
      count=10
      if [[ "$view" == mask* ]]; then count=5; fi
      for ((s=0; s<count; s++)); do
        python legacy15.py "$base" "$geom" "$view" "$s"
      done
    done
    python near15.py "$work" "$base" "$geom" collect
    python near15.py "$work" "$base" "$geom" extra
    python near15.py "$work" "$base" "$geom" actions
    python adapt15.py "$work" actions 0
    for view in rgb blur masks mask; do
      last=9
      if [[ "$view" == mask ]]; then last=4; fi
      python near15.py "$work" "$base" "$geom" "$view" $(seq 0 "$last")
      python adapt15.py "$work" "$view" $(seq 0 "$last")
    done
    python summarize15.py
    python report15.py
    python overview15.py
    bash build.sh

The standard test uses the original transitions and coverage heads. The near-goal refit changes only the supervised scoring function in a separate diagnostic. The score training labels, command distribution and effective number of independent starts all change. The command-only control is necessary because proposals are constructed relative to the initial pusher position.
