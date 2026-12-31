# Extension to the v2 experiments

Use Python 3.13 with extension/ and supplement/ next to each other, as distributed. Install extension/requirements.txt in a separate environment. The fixed comparisons are recorded in plan.md. This is an internal analysis plan, not a public preregistration.

To summarize the saved runs, run these commands from extension/:

    python analyze.py
    python figure.py

To retrain, use an empty results/ in a separate copy. The working directory matters. Reuse the original seeds 0–4 from supplement/ for A, the B touch comparison and C. The new B residual comparison runs all 20 seeds. Commands below use Bash.

    cd results
    python ../a4.py {5..19}
    for s in {5..19}; do python ../../supplement/code/modes.py "$s"; done
    for arm in one clean clean_stop roll_stop roll; do
        python ../../supplement/lorenz/experiment.py "$arm" {5..19}
    done
    python ../world_b.py {0..19}
    python ../pixels.py

World B skips existing b-*.json files. Each job uses a single Torch thread. Separate arms and disjoint seed ranges can run concurrently. Floating-point results can vary, especially in chaotic dynamics. The random baselines for A are averaged within seed. The B transition statistic compares the contact labels at steps 8 and 9. The state-dependent control uses the true simulated gap at step 9 as an oracle and cannot be used as a deployable predictor. The anisotropic Gaussian matches residual mean and covariance. The resampling control draws entire calibration residuals independently with replacement. No control conditions on the realized test residual.

The image experiment uses gym-pusht 0.1.8 with a post-solve collision callback that excludes wall hits. If pygame reports a duplicate SDL library on macOS, use opencv-python-headless in an isolated environment in place of opencv-python. The collection policy uses simulator state to choose targets. The encoder sees pixels only. The label is any pusher/T collision during the preceding control interval. This is a representation probe, not a planning benchmark.

Run `bash build.sh` from this directory with pdfLaTeX and microtype installed to regenerate the tables, figure and manuscript. Narrative text contains the reported values for the distributed runs. The manuscript and files in paper/ are © 2026 Yoshito Katayama, all rights reserved. The code is MIT licensed.
