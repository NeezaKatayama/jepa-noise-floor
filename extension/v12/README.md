# Robustness of Contact Prediction in JEPA Latent Space Beyond the Training Horizon

JEPAワールドモデルの潜在空間における長期接触予測の頑健性

Run from extension/v12 with the supplied parent directory structure. Use Python 3.13 and requirements.txt on CPU. Changes in libraries, hardware and simulator implementations can affect numerical results.

## Version history

Version 12 updates the title and archive link. The methods, data and results are unchanged from version 11.

Version 11 reorganizes the v10 results around JEPA forecasts at nine and twenty steps. The label-count audit replays the actual training sampler. A label is one distinct episode and time pair per seed. Dense 10 covers 12 distinct target times across overlapping windows. JEPA counts include only explicit contact targets for the fixed readout. Observations contain a noisy contact cue unless masked. No network was retrained for this editorial revision. The previous noise diagnostic remains reproducible from the archived outputs but is omitted from the paper.

Correction for versions 6 and 7. The manuscripts gave the centered action drift as ±0.3. The simulator used ±0.6 in training and both evaluation sets, as stated from v8 onward. See audit.md and audit.csv.

## Check the supplied results

    python audit.py
    python analyze.py
    python label_counts.py
    python tables.py
    python rgb_summary.py
    python leadplot.py
    python followup.py
    python posthoc.py
    bash build.sh

The last command uses pdfLaTeX, BibTeX, Latin Modern and microtype. See audit.md for the correction to the centered drift in the v6 and v7 text. audit.csv reports an action digest for each split and seed and counterfactual label counts. Only the ±0.6 centered component was used to train the reported models.

The analysis reads 220 JSON files in results, 16 in rgb and the archived counts in reference.csv. It checks the one-step and unrolled nine-step counts, the 80 auxiliary control counts and agreement in longer-set prevalence. counts.csv contains integer mistakes or positive counts out of 4,000 per seed. summary.csv reports percentages. paired.csv gives first minus second, percentile intervals in percentage points and exploratory unadjusted sign tests. The figure uses pointwise seed bootstrap intervals. image_scores.csv uses fractions for errors and coverage. Successes are counts out of 50. Per-trial entries in rgb contain initial coverage, peak coverage and the binary success indicator.

## One-dimensional training and evaluation

Use a fresh extraction. Jobs skip existing JSON files. In Bash, to regenerate just the four arms added in v9 while preserving the archived controls, run

    mv results original
    mkdir results
    cp original/{one,roll,supervised,direct,observed,observedcut,stop}-*.json results/
    python launch.py
    python analyze.py
    python label_counts.py
    python tables.py

To refit all seven principal arms, copy only direct, observed, observedcut and stop from original. Those four auxiliary arms can also be regenerated with the following commands in an empty results directory.

    python controls.py direct-{0..19} observed-{0..19} observedcut-{0..19} stop-{0..19}
    python check_controls.py

Training uses 20,000 episodes and a common 4,000-case test split per seed. The terminal supervised arm and dense9 share nine recurrent transitions, with labels at the last step or all nine steps. Dense10 uses random ten-transition windows. OneBlind and rollBlind mask the sensor throughout training and evaluation. Fixed denotes a frozen step-nine readout and refit denotes a new readout trained at the evaluated horizon. The v8 base results were retained from https://doi.org/10.5281/zenodo.25836671 and the auxiliary controls from https://doi.org/10.5281/zenodo.25832603. The one-dimensional runs and initial RGB pilot are carried forward from https://doi.org/10.5281/zenodo.25837565. The error-growth analysis pairs steps 9 and 20 within the same longer episodes.

## Earlier Push-T RGB pilot

    mv rgb original_rgb
    mkdir rgb
    python rgbdata.py
    python image_study.py
    python random_plan.py
    python rgb_summary.py

These commands generate the images locally, train 15 models and run the planners. The supplied data generator recreates the earlier RGB tensors. The three tensor files were compared element by element with those used for these runs. Only the simulator and outcome files are distributed. Training episodes use reset seeds 40000–40139 and 40240–40659. Readout fitting uses 40660–40859, contact evaluation 40860–41059 and planning 870000–870049. Each training seed shares the image data, contact-test windows, starts and proposed commands across methods. The random baseline was added after inspecting early planning outcomes.

## Expanded Push-T study

For a complete rerun use a fresh extraction, move runs to a backup directory and run bash rerun.sh. The script prints its temporary tensor and weight directory. The common training data and the five random initializations are reused across methods. Refer to protocol.md for the distinction between the original design and post hoc analyses.

To check contact forecasting and action selection using the included model weights without training the JEPAs again, run the following commands in Bash. The last command checks the readouts, per-episode errors and choices of all 15 models. Numerical differences between environments may affect exact comparisons. The bank command writes runs/contact-outcomes.json, so work on a copy.

    cache=$(mktemp -d)
    python vision.py "$cache" data fit
    python vision.py "$cache" data test
    python control.py "$cache" bank
    python verify_weights.py "$cache"

Regenerate the shortcut by running python planning.py "$cache" bank followed by python shortcut.py "$cache". The planning bank command also regenerates the random baseline. To compare the trained planners, copy the 15 checkpoint files from weights into the cache, then run planning.py, blockrank.py and control.py as shown in rerun.sh. Remove previously generated per-seed output files from the working copy before rerunning planning.py, which skips completed runs.

- growth.csv lists the mean change in error from step 9 to 20 and the paired difference between changes in percentage points.
- push_scores.csv reports fractions for contact errors, standard goal success, peak coverage, reachable-goal selection and block-only scores. The first native test uses start seeds 1500000–1500049. The paired differences file reports percentage points. A zero bootstrap range on a success measure that was always zero is uninformative.
- runs/{method}-{seed}.json stores episode-level mistake counts for each horizon, selection details on the reachable goals and per-start planner outcomes (initial coverage, peak coverage, success). The test starts for the reachable goals are 1400000–1400199. The rank rows contain start index, goal index, selected index, initial overlap, final overlap and random-choice success probability.
- runs/block-*.json stores block-only selections. shortcut.csv is the goal-pusher baseline. Neither measures standard Push-T goal success.
- runs/ctrl-*.json stores decisions for contact at step eight on starts 2100000–2100199 and a second native placement test on 2200000–2200049. The outcome matrix in runs/contact-outcomes.json scores all candidate sequences. selection.csv reports fractions.
- The RGB training, fitting and test splits begin at seeds 1100000, 1200000 and 1300000 respectively. Only training uses 2400 episodes. The other two splits contain 400 each. Input tensors can be generated locally with the supplied code.
