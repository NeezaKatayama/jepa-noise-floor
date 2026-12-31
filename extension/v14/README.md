# Robustness of Contact Prediction in JEPA Latent Space Beyond the Training Horizon

Run from extension/v14 with the supplied parent directory structure. Use Python 3.13 and requirements.txt on CPU. Changes in libraries, hardware and simulator implementations can affect numerical results.

## Version 14 guide

The input and policy comparisons use 5 paired seeds for each mask pipeline and 10 for each RGB pipeline. The mixed policy sees the simulated block pose during collection. The uniform policy draws all four target positions independently of the scene before reset. Results are paired within each pipeline. The earlier RGB pilot used a different network and fewer episodes. It remains a separate experiment.

### Recreate the tables and figure

The following commands use the supplied prediction logs. They require no simulator training. Run from this directory.

    python summarize14.py
    python audit14.py
    python report14.py
    python replay14.py
    bash build.sh

The replay step checks each action and coverage trace for both simulator controllers in a new environment. The figure and tables in the main text use the data in the five CSV files below.

- forecasts14.csv reports ordinary and balanced error and terminal prevalence in percent. The three arrays in each pixel/forecast file for a given setting are false negatives, false positives and positives for each of 400 episodes with nine windows each. Original is the original transition. Refit is the fresh transition trained on observed states. White and standard use the specified training-code transformations. Swap exchanges red and blue. Shuffle cyclically shifts the test episodes by one.
- geometry14.csv records train-code covariance condition numbers, numbers of eigenvalues clipped during whitening and held-out linear probe scores. Gap is a nonnegative distance derived from the simulator at the frame time. The diagnostic in pixel/direction-mask-* removes one direction at a time after whitening. The three random removals share seed-specific directions across training arms.
- choices14.csv measures contact and goal coverage under the two ranking rules. The action indices in pixel/control-* index runs/choices.json. Each of 300 starts has one shared set of 16 target pairs. Goal ranking is trained with extra simulator coverage labels.
- placement14.csv lists means and threshold crossings in percent and native successes out of 50 starts per seed. The RGB controllers rank proposed commands using a coverage readout. The same resets are reused across all methods and seeds. Matched and reference use simulator state and a simulator model. They are diagnostic controls. The reference also changes proposals, refinement and the objective.
- contrasts14.csv contains paired differences and 95% percentile intervals. For errors, first is observed and second is unrolled. For physical scores, control and planning outcomes the order is unrolled minus observed. Other labels specify the direction directly. Mask_minus_rgb compares the two within-encoder-training contrasts on the first five paired window samplers. Values are percentage points except for R-squared differences. All intervals condition on training and fitting episodes.

The pipeline labels mask and maskopen denote engineered features under mixed and uniform collection, respectively. Mix and open denote pooled RGB under the same two policies. Action-only controls are repeated across the two visual pipelines of the same policy for convenient lookup. They are fitted only once per policy. See protocol14.md for the sequence of exploratory decisions and the extra checks added after inspecting results.

### Refit or retrain from scratch

On GitHub, the 50 additional models are in checkpoints14. When using Zenodo, extract the reproduction archive and both RGB checkpoint archives into the same root, keeping their directory structure. The original 15 image checkpoints remain in weights. The new checkpoints contain only parameter dictionaries. To regenerate all results including the simulator controls in a temporary copy, choose one of the following commands.

    bash rerun14.sh refit
    bash rerun14.sh train

The first uses the 40 supplied CNN models and the ten new uniform-policy mask models. The second retrains those 50 from generated images. Both regenerate observations, rebuild the transitions and probes, evaluate actions and placement, and check summary outputs. The script takes substantial CPU time and retains its printed scratch directory. Exact predictions and optimizer paths can change across software and hardware. The earlier mixed mask encoder checkpoints are held fixed in both commands. The earlier image study section explains their training.

## Version history

Version 14 adds a learned RGB pipeline, open-loop collection, tests of conditioning and physical readout, color interventions and simulator planning controls. The paper retains the earlier mask, one-dimensional and pilot comparisons in the appendices. The mask refit intervals from the earlier analysis and current bootstrap differ slightly because of new resampling draws.

### Reproduce the earlier Push-T follow-ups

Run the following from this directory. The first command recomputes the mixed mask comparisons and paired intervals from the supplied JSON logs. The second builds a temporary copy, regenerates the RGB data, fits all 30 replacement transitions, repeats action selection and replanning, and compares the 36 new logs. It uses the 15 supplied image checkpoints, five parallel jobs and the same simulator version as the original experiment. The scratch path is printed and retained. Discrete results must match exactly. Floating point roundoff up to 1e-12 is allowed. Reproducing the entire pipeline with a different numerical environment can give larger differences.

    python summary13.py
    bash verify13.sh

- frozen.csv gives episode-aggregated error per seed. Each runs/frozen-*.json contains errors by test episode. The first key component identifies the original encoder and the second the new training regime.
- choices.csv reports contact and coverage in percent. The same 300 candidate sets are reused. Uniform and nearest are deterministic summaries repeated in each seed column, and oracle maximizes each metric independently. runs/choices.json records all outcomes and initial coverage. Per-model files store the selected indices.
- replan.csv reports native successes out of 50 and mean peak coverage in percent. runs/replan-*.json stores initial coverage, peak coverage and the success flag for each trial.
- contrasts13.csv reports first minus second in percentage points. In choices and contrasts, goal denotes the separately supervised coverage score. All bootstrap intervals are exploratory.
- followup13.md describes the order of the analyses. The new tests reuse the original image checkpoints. The earlier rerun.sh handles the pre-existing expanded image study.

### Earlier versions

Version 13 adds frozen-encoder comparisons and tests contact and placement under the same proposed actions. The primary Push-T placement test still has zero successes. The one-dimensional results are unchanged.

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
