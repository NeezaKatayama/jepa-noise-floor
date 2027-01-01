# Rollout Training and the Robustness of Contact Forecasts in JEPA Latent Space

ロールアウト学習とJEPAの潜在空間における接触予測の頑健性

Yoshito Katayama (2027) · [Read v19](extension/v19/main.pdf) · [Zenodo v19](https://doi.org/10.5281/zenodo.25853454) · [Results](extension/v19/README.md) · [Reproduction guide](extension/v19/GUIDE.md)

## Companion theory paper

[Noise Stability of Discrete Modes in Gaussian-Regularized JEPA World Models](theory/main.pdf) · [Standalone DOI](https://doi.org/10.5281/zenodo.25855244) · [Source and reproduction files](theory/)

The theory paper derives a bound on decoding error under independent Gaussian noise. The empirical paper above tests how rollout training affects contact forecasts after replacing the transition. Cite the [standalone theory edition](https://doi.org/10.5281/zenodo.25855244) for the bound and [v19](https://doi.org/10.5281/zenodo.25853454) for the transition experiments. The [original v5](https://doi.org/10.5281/zenodo.25831176) remains in the version history.

## Version 19

**Can a new transition still use what the encoder learned during rollout training?** On Push-T we trained four adapters per seed on frozen DINOv2 features. Each adapter then received three fresh transitions. We used ten new paired seeds and 800 new test episodes. The [primary comparison](extension/v19/protocol.md) blocks gradients through intermediate inputs in both training conditions.

| Test | Observed inputs | Prediction feedback | Error reduction in points, 95% interval |
| --- | ---: | ---: | ---: |
| Push-T forecast with a fresh observed-input transition, detached | 31.89% | 29.13% | 2.76 [1.04, 4.57] |
| Push-T actual endpoint image, detached | 22.25% | 20.01% | 2.24 [0.55, 3.88] |
| Push-T forecast with a fresh observed-input transition, full gradients | 34.64% | 31.31% | 3.33 [1.78, 5.42] |
| One-dimensional step twenty with a fresh transition and fixed step-nine head | 6.87% | 4.65% | 2.22 [1.24, 3.25] |

The forecasting advantage survived replacement. With detachment, classification from real endpoint images improved too. Latent errors fell after whitening, while measured local sensitivity rose. The results leave the cause open. An initial-image and command classifier with 21,600 labels achieved 28.18% error. No improvement in standard placement has been established.

The [paired results and diagnostics](extension/v19) include continued training of the original dynamics, direct supervision, a fixed classifier on Push-T, twenty paired one-dimensional fits and the limitations of earlier planning and FetchPush tests.

## Version 18

**Robustness of Contact Prediction in JEPA Latent Space Beyond the Training Horizon**

JEPAワールドモデルの潜在空間における長期接触予測の頑健性

Yoshito Katayama (2026) · [Read v18](extension/v18/main.pdf) · [Zenodo v18](https://doi.org/10.5281/zenodo.25852456) · [Reproduction guide](extension/v18/README.md)

**Which part of the forecasting advantage survives a new transition?** On Push-T, we froze the learned encoder and trained a replacement transition on observed states. We then compared eight-step forecasts with separate classifiers that saw the real final image. The first comparison below uses the same 3,600 evaluation windows in every row. The reported errors use ordinary class frequencies.

| Visual input | Forecast, observed training | Forecast, unrolled training | Final image, observed training | Final image, unrolled training |
| --- | ---: | ---: | ---: | ---: |
| Masks and geometry | 22.45% | 18.33% | 18.26% | 16.48% |
| Masks only | 36.80% | 24.54% | 21.79% | 20.41% |
| RGB, small CNN | 42.23% | 43.18% | 44.71% | 43.71% |
| RGB, DINOv2 with learned adapter | 33.28% | 30.41% | 22.34% | 22.86% |

With a frozen DINOv2 backbone, unrolling improved prediction by **2.87 points** (exploratory paired 95% interval 1.01 to 4.89). The command-only reference made 35.00% errors. The corresponding improvement on real final frames was −0.52 points (−1.87 to 0.84). This comparison depends on the readout, and a collision can end before the frame is sampled.

**Check on 800 new Push-T episodes.** We [fixed the evaluation protocol](extension/v18/holdout/protocol.md) before generating an additional 7,200 windows. For the same ten DINOv2 pairs, fresh-transition error fell from **33.93% to 29.62%** (gain 4.31 points, paired interval 2.76 to 6.09). Commands alone gave 35.92%. The gain on real final images was 0.60 points (−0.54 to 1.73). The difference in gains was 3.71 points (2.17 to 5.36). These are new test episodes with the same fitted models and collection policy. [Scores and replay](extension/v18/holdout)

In one dimension, the first four paired runs retained a 3.50-point advantage at step twenty after replacement (8.01% to 4.51%). The twenty-seed comparison below uses the original transitions. No learned planner solved standard placement. The state-based FetchPush comparison was inconclusive. See the appendices for the readout loss, planning, the second simulator and the separate LeWorldModel reference.

[Analysis and experiment scripts](extension/v18/studies) · [Paired estimates](extension/v18/studies/dinostats.csv) · [Scope](extension/v18/plan18.md)

### Previous release

[Read v17](extension/v17/main.pdf) · [Zenodo v17](https://doi.org/10.5281/zenodo.25851462) · [Reproduction guide](extension/v17/README.md)

## Version 17

**Does adding targets suffice?** In one-dimensional pushing, the two ten-step models use the same target windows and update count. Each classifier is fitted at step nine and then held fixed. On the independent long trajectories, feedback reduced step-twenty error by **9.27 percentage points** relative to ten observed inputs (paired exploratory 95% interval 8.07 to 10.59). All 20 seeds favored unrolling. This comparison changes both prediction feedback and the gradient path.

| Training inputs | Step 9 | Step 15 | Step 20 |
| --- | ---: | ---: | ---: |
| One step | 3.02% | 6.57% | 10.73% |
| Ten observed inputs | 2.86% | 6.65% | 11.58% |
| Ten-step rollout | 1.75% | 1.98% | 2.31% |

**Does the input matter on Push-T?** With the same small convolutional architecture across views, error after transition replacement fell from 36.80% to 24.54% on binary object masks. Neither RGB view showed a clear improvement. The command-only classifier made fewer mistakes (35.00%) than either native RGB model (42.23% and 43.18%). The experiment leaves the effect on stronger RGB encoders unresolved. No learned planner solved standard placement.

[Control code](extension/v17/observed_input_20step.py) · [Counts by seed](extension/v17/observed_input_20step.csv) · [Paired estimates](extension/v17/contrasts17.csv) · [Image table verification](extension/v17/vision17.py) · [Research record](extension/v17/research-record.md)

[Read v16](extension/v16/main.pdf) · [Zenodo v16](https://doi.org/10.5281/zenodo.25840657) · [Reproduction guide](extension/v16/README.md)

## Version 16

This 15-page edition returns to the crossed Push-T experiment, action selection and one-dimensional study in [v13](extension/v13/main.pdf). It defines three comparisons explicitly and adds an analysis of initial goal overlap. The [matched RGB and mask experiments](extension/v15/main.pdf) provide context for how far the result generalizes.

**Does the advantage survive transition replacement?** With palette masks and geometric features, eight-control contact error fell from **22.45% to 18.33%** when both replacement transitions used observed inputs. All five matched seeds favored the unrolled encoder across all three refit regimes.

**Which pushes account for the difference?** Choosing by predicted coverage instead of contact raised mean endpoint overlap by **4.56 percentage points** on the same 300 starts. The 121 starts with some initial overlap accounted for 3.97 points of this difference. The remaining 179 starts accounted for 0.59 points. This exploratory breakdown uses the original choices. None of the learned planners solved standard placement.

**How fast does the decision degrade?** On the independent one-dimensional trajectories, fixed-readout error grew by 7.71 points from step nine to step twenty after one-step training and 0.56 points after unrolled training. The difference in growth was positive in every paired seed.

[Paired analysis](extension/v16/paired16.py) · [Initial-overlap results](extension/v16/overlap16.csv) · [Study scope](extension/v16/plan16.md) · [Research record](extension/v16/research-record.md)

[Read v15](extension/v15/main.pdf) · [Zenodo v15](https://doi.org/10.5281/zenodo.25839699) · [Reproduction guide](extension/v15/README.md)

## Version 15

**Can a new transition use a better image representation?** We trained 60 Push-T models, pairing ten seeds across three views and two training conditions. All views use the same 74,136-parameter encoder and the same trajectories. Each model was trained over four transitions and evaluated at eight. We froze the encoder and fitted a fresh transition using observed states.

| Input | Observed | Unrolled | Error reduction in points [exploratory 95% interval] |
| --- | ---: | ---: | ---: |
| Native 96 × 96 RGB | 42.23% | 43.18% | −0.94 [−3.70, 1.91] |
| RGB with 3 × 3 cell averages | 41.93% | 41.04% | 0.89 [−2.18, 3.91] |
| Binary mask maps | 36.80% | 24.54% | 12.26 [9.78, 14.91] |

The reduction was **13.20 percentage points larger with mask maps than native RGB** [9.72, 16.67]. It favored masks in all ten pairs. These maps use the simulator palette to identify the pusher, block and visible target. They supply no centroids or moments. The native and averaged RGB intervals both include zero.

**Geometry and collection policy.** A separate encoder uses masks, centroids and moments. After removing four directions associated with the physical gap, the unrolled encoder retained a nonlinear gap R² of 0.947, while linear R² fell below zero. With equal class weights in readout fitting and evaluation, the error reduction for this engineered encoder was 4.14 points with mixed commands and 1.74 with uniform commands. These five-seed results leave the role of the collection policy partly unresolved.

**Placement.** None of the 60 matched networks solved standard placement on the 50 shared starts. In a separate near-goal diagnostic, the unrolled RGB controller finished above 95% overlap on 2.25% of starts before refitting its coverage head and 49.85% after fitting on disjoint near-goal examples. Commands alone reached 68.50% with that additional supervision. The near-goal proposals use privileged geometry.

[Forecasts](extension/v15/forecasts15.csv) · [Probes](extension/v15/probes15.csv) · [Standard placement](extension/v15/native15.csv) · [Near-goal choices](extension/v15/near15.csv) · [Intervals](extension/v15/intervals15.csv) · [Design and follow-up](extension/v15/protocol15.md)

[Read v14](extension/v14/main.pdf) · [Zenodo v14](https://doi.org/10.5281/zenodo.25839005) · [Reproduction guide](extension/v14/README.md)

## Version 14

**Does the encoder advantage survive a change in visual input?** We replaced the transition and refitted it on observed states. On the same mixed-policy Push-T trajectories, the contact error changed from **22.45% to 18.33%** with engineered mask features (five seeds) and from **40.70% to 40.99%** with a CNN trained on pooled RGB (ten seeds). The RGB interval includes zero. The comparison changes both the architecture and preprocessing.

**What explains the gap?** With mask features the difference persisted after whitening. Physical separation was easier to decode from the unrolled encoder. Removing the linear gap direction had no greater cost than removing a random direction. A separate experiment samples all targets independently of the block. Balanced errors show how contact prevalence affects the comparison.

**Can the planner solve the task?** Two diagnostic controllers use the simulator's internal state and simulated trajectories. The controller with the same search rules reached the native goal in 12 of 50 starts. A controller that also changed proposals, refinement and scoring reached it in 39. Both success rates belong to privileged controllers. No learned image planner succeeded on any of the 50 starts.

[Forecasts](extension/v14/forecasts14.csv) · [Physical probes](extension/v14/geometry14.csv) · [Action selection](extension/v14/choices14.csv) · [Placement](extension/v14/placement14.csv) · [Paired intervals](extension/v14/contrasts14.csv) · [Design and analysis order](extension/v14/protocol14.md)

Yoshito Katayama (2026) · [Read v13](extension/v13/main.pdf) · [Zenodo v13](https://doi.org/10.5281/zenodo.25838722) · [Reproduction guide](extension/v13/README.md)

## Version 13

**What survives when the transition is replaced?** On Push-T we discarded the original transition and froze the image encoder. With a fresh transition trained only on observed inputs, eight-step contact error was **22.45%** for the encoder trained on observations and **18.33%** for the encoder trained through predictions. All five seeds favored the latter across three refit regimes. This test does not establish uniqueness to JEPA.

**What does contact predict about placement?** On 300 new starts, selecting for contact with the unrolled model yielded **79.0%** terminal contact but only **2.26%** mean goal coverage. Selecting for predicted coverage with additional supervision gave **6.82%** coverage. None of the proposed sequences reached the standard placement threshold. In a separate closed-loop test, the coverage planner reached **20.94%** mean peak coverage with the unrolled model and **zero successes** on 50 shared starts across five seeds.

[Refits](extension/v13/frozen.csv) · [Action selection](extension/v13/choices.csv) · [Replanning](extension/v13/replan.csv) · [Paired intervals](extension/v13/contrasts13.csv) · [Study design](extension/v13/followup13.md)

Yoshito Katayama (2026) · [Read v12](extension/v12/main.pdf) · [Zenodo v12](https://doi.org/10.5281/zenodo.25838382) · [Reproduction guide](extension/v12/README.md)

## Version 12

We test whether a contact classifier fitted at step nine remains accurate at step twenty, twice the JEPA training horizon. In a one-dimensional pushing task, training on predicted states reduced twenty-step error from **10.73% to 2.31%**. Without the touch sensor, error fell from **14.57% to 4.87%**.

[Forecast errors by horizon](extension/v12/figures/transfer.pdf) · [Label counts](extension/v12/labels.csv) · [Paired differences](extension/v12/paired.csv)

Version 12 updates the title and archive link. The methods, data and results are unchanged from version 11.

Yoshito Katayama (2026) · [Read v11](extension/v11/main.pdf) · [Zenodo v11](https://doi.org/10.5281/zenodo.25837998) · [Reproduction guide](extension/v11/README.md)

## Version 11

Training on predicted states reduced nine-step contact error from **3.03% to 1.70%**. On independent episodes at twice the training horizon, twenty-step error fell from **10.73% to 2.31%**. Without the touch sensor the corresponding reduction was **14.57% to 4.87%**. All three comparisons favored unrolled training in every paired seed.

[Figure 1 on shared axes](extension/v11/figures/transfer.pdf) · [Explicit label counts](extension/v11/labels.csv) · [Paired differences](extension/v11/paired.csv)

The fixed JEPA classifier used 4,000 labeled examples per seed. Direct terminal supervision used 20,000 labels, Dense 9 used 180,000, and Dense 10 used 240,000 distinct episode–time labels across overlapping windows. The unmasked JEPA also receives a noisy contact cue in its observations. The mean twenty-step difference from Dense 10 was uncertain. The revised manuscript moves the additional readout results and Push-T studies to the appendices.

[Read v10](extension/v10/main.pdf) · [Zenodo v10](https://doi.org/10.5281/zenodo.25837771) · [Reproduction guide](extension/v10/README.md)

## Version 10

**At twice the training horizon**, contact error on a one-dimensional pushing task was 2.310% after ten-step training and 10.734% after one-step training. The same 80,000 independent trajectories were evaluated at steps 9, 15 and 20, holding each step-nine classifier fixed. Error grew by 0.561 versus 7.711 percentage points between steps 9 and 20. The difference in growth was positive in all 20 seeds. The comparison is exploratory and reuses the v9 test results. [Paired analysis](extension/v10/growth.csv) · [Figure](extension/v10/figures/transfer.pdf) · [Action distribution audit](extension/v10/audit.md)

**New Push-T image study.** We trained 15 models on a common set of 2,400 simulated episodes. Color masks and spatial moments were computed from RGB frames. Each contact horizon used a separately trained probe. The third column below is a post hoc test of selecting an action sequence that makes contact at step eight.

| Training | Eight-step contact error | Terminal contact after selection | Standard placement success |
|---|---:|---:|---:|
| One step | 27.67% | 52.8% | 0% |
| Four observed transitions | 24.22% | 67.8% | 0% |
| Four predicted transitions | 17.71% | 74.3% | 0% |

Contact gains did not translate to successful block placement. A separate reachable-goal ranking diagnostic admitted a shortcut using the visible pusher. See the paper for controls and limitations. [Forecasts and planning](extension/v10/push_scores.csv) · [Additional control trials](extension/v10/selection.csv) · [Weights](extension/v10/weights)

## Version 9

[Previous paper](extension/v9/main.pdf) · [Zenodo v9](https://doi.org/10.5281/zenodo.25837565) · [Reproduction guide](extension/v9/README.md)

When does training on predicted states help a JEPA forecast contact? In one-dimensional pushing, the benefit persisted beyond the training horizon and after removing the touch channel. The supervised comparison depends strongly on when the model receives labels.

| Training | 9 actions | 15 actions | 20 actions |
|---|---:|---:|---:|
| One-step JEPA | 3.023% | 6.574% | 10.734% |
| Unrolled JEPA | 1.749% | 1.975% | 2.310% |
| Recurrent, terminal label | 0.856% | 15.365% | 28.681% |
| Recurrent, labels at steps 1–9 | 0.549% | 1.479% | 3.248% |
| Recurrent, labels throughout ten-step windows | 0.468% | 0.901% | 2.070% |
| One-step JEPA without touch | 5.038% | 9.344% | 14.568% |
| Unrolled JEPA without touch | 3.104% | 3.841% | 4.871% |

Mean contact errors from 20 paired seeds on independent test trajectories with fixed readouts. At step 20, unrolled JEPA minus dense ten-step supervision was +0.240 percentage points (95% paired interval −0.111 to +0.565). Equivalence was not tested. [Seed counts](extension/v9/counts.csv) · [Paired comparisons](extension/v9/paired.csv)

**RGB Push-T pilot.** Five seeds per condition, 560 training episodes and 50 planning starts. Contact errors were 38.63% for one-step training and 38.38% for four unrolled steps. No planner reached the success threshold. The image results do not establish a planning benefit. [Per-seed scores](extension/v9/image_scores.csv)

**Correction.** The v6 and v7 manuscripts misstated the centered component of the action drift as ±0.3. The code in v6–v8 used ±0.6 for training and evaluation. [Reproduction audit](extension/v9/audit.md)

[Version 8 manuscript](extension/v8/main.pdf) · [Zenodo v8](https://doi.org/10.5281/zenodo.25836671)

Training a JEPA on its own predictions improved contact forecasting in a one-dimensional pushing task. At step nine, error fell from **3.030% to 1.701%** across 20 seeds and 80,000 shared test cases. A recurrent classifier with the same encoder and transition trained directly on terminal labels achieved **0.778%**. The supervision differs across these two approaches.

## Version 8

On independent episodes, the benefit of training JEPA through ten predictions persisted beyond the training window. The table uses each model’s original step-nine readout without retraining.

| Forecast horizon | One-step JEPA | Unrolled JEPA |
|---|---:|---:|
| 9 actions | 3.023% | 1.749% |
| 15 actions | 6.574% | 1.975% |
| 20 actions | 10.734% | 2.310% |

The unrolled model also had lower error with separately refitted readouts. These tests use a noisy touch cue and simulated dynamics. [Seed-level counts](extension/v8/counts.csv) · [Paired intervals](extension/v8/paired.csv) · [Horizon comparison](extension/v8/figures/horizons.pdf)

## Version 7

[Previous paper](extension/v7/main.pdf) · [Archive](https://doi.org/10.5281/zenodo.25832603) · [Reproduction guide](extension/v7/README.md)

How the model trains changes the ranking of contact forecasters. With the same 20,000 World B training episodes per seed, a supervised classifier beats the one-step JEPA pipeline. A JEPA trained through its own predictions beats both. All models face the same nine-action test, with 4,000 test cases per seed across 20 seeds.

| Method | Contact error |
|---|---:|
| One-step training | 3.030% |
| Supervised classifier, three hidden layers of width 256 | 2.525% |
| Ten observed transitions | 2.835% |
| Ten unrolled transitions | 1.701% |
| Known simulator equations | 0.055% |

The supervised classifier gets 20,000 contact labels. JEPA sees intermediate observations and uses a separate 4,000-label probe. The physics reference uses privileged knowledge. See [paired differences and gradient controls](extension/v7/differences.csv) and [counts](extension/v7/counts.csv).

**The three-step LeWorldModel result depends on the evaluation setting.** On 2,220 windows from the original Push-T expert data with full-column action normalization, the forecast and noisy future features give 18.39% and 18.85% balanced ridge error. The paired difference is −0.46 percentage points (95% group bootstrap interval −2.92 to 1.79). The positive custom-policy gap in v6 did not recur. The frozen checkpoint may have seen expert demonstrations during pretraining. Contact comes from simulator replay. [Expert scores](extension/v7/expert.csv) · [Replay sensitivity](extension/v7/restricted.csv) · [Normalization check](extension/v7/robustness.csv)

## Version 6

[Previous paper](extension/v6/main.pdf) · [Archive](https://doi.org/10.5281/zenodo.25832095)

- **World B.** On 80,000 trajectories across 20 seeds, a position estimator with known dynamics made 44 errors (0.055%). A probe on nine-step predictions made 2,424 errors (3.030%). The attainable physics reference bounds optimal risk from above in population. The numerical posterior is approximate. Direct neural probes on the initial observation or code plus actions did worse than the rollout. [Paired estimates](extension/information/paired.csv)
- **Frozen LeWorldModel.** We evaluated the [public Push-T checkpoint](https://huggingface.co/quentinll/lewm-pusht/tree/22b330c28c27ead4bfd1888615af1340e3fe9052) on 2,000 simulated episodes under a custom policy. At three prediction steps, balanced error was 21.94% for the forecast and 16.10% for the noisy target with ridge readout. At one step, the interval for the difference included zero. This comparison does not measure optimal predictability from pixels. [Readout results](extension/information/lewm.csv)
- **Scope.** The main comparisons concern the fitted forecasting and decoding pipeline. They cannot locate irreversible information loss in the encoder or predictor. The two experiments use different contact definitions and metrics.

[World B seed-level errors and LeWM comparisons](extension/v6/figures/comparison.pdf)

The code is MIT licensed. The manuscript and typesetting files in extension/v6 and extension/paper are © 2026 Yoshito Katayama, all rights reserved. Author contributions and AI assistance are described in the paper.

## Publication history

Versions 6–7 appeared as *Contact Prediction in JEPA World Models: Input Information, Rollout Error and Gaussian Noise*. Versions 2–5 appeared as *Noise Stability of Discrete Modes in Gaussian-Regularized JEPA World Models*. The [original preprint](https://doi.org/10.5281/zenodo.25786044) was titled *Does a Gaussian Latent Blur Contact? Noise Robustness of Discrete Modes in JEPA World Models*. All versions belong to the same study.

[Version 5](https://doi.org/10.5281/zenodo.25831176) · [Version 4](https://doi.org/10.5281/zenodo.25830807) · [Version 3](https://doi.org/10.5281/zenodo.25830254) · [Version 2](https://doi.org/10.5281/zenodo.25829342)

## Version 5

[Read version 5](extension/paper/main.pdf) or follow the [reproduction instructions](extension/README.md). The manuscript and its typesetting files in extension/paper are © 2026 Yoshito Katayama, all rights reserved. The repository's MIT license applies to the code.

The [extended Push-T search](extension/pusht/boundary_README.md) adds 20 fits at weights 30 and 100. Validation selected 30 for SIGReg and 10 for VICReg. On 200 fresh test episodes, mean noisy contact error at these weights was 42.37% and 46.14%, respectively. All four paired intervals comparing weights 30 and 100 with 10 included zero. See [Table 8 and seed-level estimates](extension/pusht/boundary_summary.csv).

## Version 4

The [Push-T follow-up](extension/pusht/README.md) covers 40 training runs. It compares 140 and 560 training episodes, 600 and 3,000 updates, and three regularization weights. Both methods selected weight 10 on validation data. On 200 new test episodes, mean noisy contact error was 43.94% for SIGReg and 46.73% for VICReg, compared with 47.59% for constant non-contact predictions. Both paired intervals against the constant classifier included zero. See [Table 7 results](extension/pusht/summary.csv) and [paired changes](extension/pusht/changes.csv).

## Earlier experiments

Selected World A–C contrasts cover 20 seeds. [Seed-level results](extension/seeds.csv) and [paired comparisons](extension/effects.csv) distinguish the pooled estimates from the added seeds. In World B, nine-step predictions yielded 3.03% mean contact error versus 0.545% with energy-matched isotropic noise. In the original short Push-T experiment, neither noisy image probe beat the constant baseline on average. The five image runs per method share a single set of episodes.

Yoshito Katayama conceived and directed the study, proposed the connection to dynamical systems reconstruction, and directed the follow-up investigations into training horizon, prediction errors, seed variation and image inputs. Version 5 details author contributions and AI assistance on pages 19–20.

## Reproducing version 2

The [supplement](supplement/README.txt) contains the unpacked Zenodo archive. The root scripts reproduce the original study. To regenerate the revised analyses from saved runs, use a Python 3.13 environment with NumPy, SciPy, PyTorch and Matplotlib. The verification run used versions 2.2.4, 1.16.0, 2.16.0 and 3.10.1, respectively. The archived requirements retain the original pins.

    cd supplement
    python analysis.py
    python summarize.py
    python plot.py
    cd lorenz
    python check.py
    python report.py

- **World A.** [PCA and probe diagnostics](tex/figures/fig5.pdf) show how the learned mode direction aligns with principal components at 16 dimensions. [Paired contrasts](supplement/contrasts.csv) include seed-level differences and bootstrap intervals.
- **World B.** The touch ablation below compares the effects of regularization with and without the touch channel.
- **World C.** The [Lorenz-63 controls](supplement/lorenz/README.txt) use five training conditions and five matched seeds at 16 dimensions and SIGReg weight 1. With temporal gradients cut, feeding back predictions improved both distribution and spectrum errors. Restoring temporal gradients improved both further. Each primary paired comparison gave a two-sided sign-test p-value of 0.0625. These exploratory results do not establish distribution shift as the mechanism. See the [figure](tex/figures/mechanism.pdf), [paired effects](supplement/lorenz/effects.csv) and [comparison with archived runs](supplement/lorenz/replication.csv).

## Original study setup

    pip install -r requirements.txt

A CPU is enough. The original sweep takes about two hours on two cores.

## Reproduce the original study from the repository root

Remove or rename the included `b?.jsonl`, `c?.jsonl` and `d?.jsonl` before a full re-run, because the scripts append to them.

| Command | Experiment | Output |
| --- | --- | --- |
| `python exp_a.py` | Partitions of Gaussian space against the floor | `a.json` |
| `python exp_c.py 0 & python exp_c.py 1` | World A: state fills the space (60 models) | `c0.jsonl`, `c1.jsonl` |
| `python run.py 0 & python run.py 1` | World B: contact (60 models) | `b0.jsonl`, `b1.jsonl` |
| `python exp_l.py 0 & python exp_l.py 1` | World C: Lorenz-63 (60 models) | `d0.jsonl`, `d1.jsonl` |
| `python sw_check.py` | Regime-switching bound | printed |
| `python figs.py` and `python figs_l.py` | Figures and table rows | `tex/` |

The argument `0` or `1` selects half of the runs, so that two processes can share the work.

## Appendix A — touch ablation

Run `python touch_ablation.py > replication.jsonl` to retrain all 20 models for the paired comparison. The archived results are in `touch_ablation.jsonl`. The script uses the original World B training and probe code. Masking sets the last input to zero after rendering in both training and evaluation, preserving the random draws. The ten unmasked controls repeat existing conditions.

At latent dimension 16 and noise scale 0.5, raising the SIGReg weight from 1 to 10 reduced mean contact error from 0.0571 to 0.0087 with touch. Without touch, the means were 0.1007 and 0.1043. These descriptive results cover five seeds. Eight controls matched the published errors exactly and two differed by one frame out of 40,000. The additional runs used Python 3.13, PyTorch 2.16.0, NumPy 2.2.4 and SciPy 1.16.0 on Apple silicon.

## Files

- `floor.py`: the error floor
- `train.py`: the JEPA, SIGReg, VICReg and mode-wise SIGReg
- `env.py`: World B
- `run.py`, `exp_c.py`, `exp_l.py`: training and evaluation

SIGReg here is a compact reimplementation, not the reference code.

## Use of generative AI

The author reports that Claude (Anthropic) was used only to translate the original manuscript into English. The earlier statement attributing the study code to Claude was incorrect. Codex assisted with manuscript and documentation revisions, implementation and execution of the additional experiments, and analysis of the results.
