# Training Through Predictions Improves Contact Forecasting in a JEPA World Model

Run from extension/v9 with the supplied parent directory structure. Use Python 3.13 and requirements.txt on CPU. Changes in libraries, hardware and simulator implementations can affect numerical results.

## Check the supplied results

    python audit.py
    python analyze.py
    python tables.py
    python rgb_summary.py
    bash build.sh

The last command uses pdfLaTeX, BibTeX, Latin Modern and microtype. See audit.md for the correction to the centered drift in the v6 and v7 text. audit.csv reports an action digest for each split and seed and counterfactual label counts. Only the ±0.6 centered component was used to train the reported models.

The analysis reads 220 JSON files in results, 16 in rgb and the archived counts in reference.csv. It checks the one-step and unrolled nine-step counts, the 80 auxiliary control counts and agreement in longer-set prevalence. counts.csv contains integer mistakes or positive counts out of 4,000 per seed. summary.csv reports percentages. paired.csv gives first minus second, percentile intervals in percentage points and exploratory unadjusted sign tests. The figure uses pointwise seed bootstrap intervals. image_scores.csv uses fractions for errors and coverage. Successes are counts out of 50. Per-trial entries in rgb contain initial coverage, peak coverage and the binary success indicator.

## Training and evaluation

Use a fresh extraction. Jobs skip existing JSON files. In Bash, to regenerate just the four added arms while preserving the archived controls, run

    mv results original
    mkdir results
    cp original/{one,roll,supervised,direct,observed,observedcut,stop}-*.json results/
    python launch.py
    python analyze.py
    python tables.py

To refit all seven principal arms, copy only direct, observed, observedcut and stop from original. Those four auxiliary arms can also be regenerated with the following commands in an empty results directory.

    python controls.py direct-{0..19} observed-{0..19} observedcut-{0..19} stop-{0..19}
    python check_controls.py

Training uses 20,000 episodes and a common 4,000-case test split per seed. The terminal supervised arm and dense9 share nine recurrent transitions, with labels at the last step or all nine steps. Dense10 uses random ten-transition windows. OneBlind and rollBlind mask the sensor throughout training and evaluation. Fixed denotes a frozen step-nine readout and refit denotes a new readout trained at the evaluated horizon. The v8 base results were retained from https://doi.org/10.5281/zenodo.25836671 and the auxiliary controls from https://doi.org/10.5281/zenodo.25832603. The previous pilot on a different drift range is excluded.

## Push-T RGB pilot

    mv rgb original_rgb
    mkdir rgb
    python rgbdata.py
    python image_study.py
    python random_plan.py
    python rgb_summary.py

These commands generate the images locally, train 15 models and run the planners. The supplied data generator recreates the earlier RGB tensors. The three tensor files were compared element by element with those used for these runs. Only the simulator and outcome files are distributed. Training episodes use reset seeds 40000–40139 and 40240–40659. Readout fitting uses 40660–40859, contact evaluation 40860–41059 and planning 870000–870049. Each training seed shares the image data, contact-test windows, starts and proposed commands across methods. The random baseline was added after inspecting early planning outcomes.
