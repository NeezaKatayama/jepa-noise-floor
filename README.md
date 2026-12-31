# Noise Stability of Discrete Modes in Gaussian-Regularized JEPA World Models

Yoshito Katayama (2026) · [Latest paper and supplement, v5](https://doi.org/10.5281/zenodo.25831176) · [v4](https://doi.org/10.5281/zenodo.25830807) · [v3](https://doi.org/10.5281/zenodo.25830254) · [v2](https://doi.org/10.5281/zenodo.25829342) · [Original preprint](https://doi.org/10.5281/zenodo.25786044)

**Previously titled** [*Does a Gaussian Latent Blur Contact? Noise Robustness of Discrete Modes in JEPA World Models*](https://doi.org/10.5281/zenodo.25786044). The current paper extends that study with additional training seeds, prediction error analysis and simulated Push-T experiments.

## Research overview

Can a world model still tell whether two objects are touching when noise perturbs its internal representation? This repository contains the paper, PyTorch code and experimental results for a study of joint-embedding predictive architecture (JEPA) world models.

We apply Borell’s noise-stability theorem to a standard Gaussian representation with independent isotropic Gaussian noise of scale τ. For two equally likely modes, the lowest possible decoding error is arctan(τ)/π, regardless of the number of latent dimensions.

We then test learned representations in four simulated environments, including Lorenz-63 and image-based Push-T. In one pushing experiment, contact error averaged **3.03% after nine prediction steps** versus **0.545% with independent Gaussian noise** calibrated to the same residual energy. The difference illustrates why noise sensitivity and prediction accuracy need separate measurements.

## Version 5

[Read the paper](extension/paper/main.pdf) or follow the [reproduction instructions](extension/README.md). The manuscript and its typesetting files in extension/paper are © 2026 Yoshito Katayama, all rights reserved. The repository's MIT license applies to the code.

The [extended Push-T search](extension/pusht/boundary_README.md) adds 20 fits at weights 30 and 100. Validation selected 30 for SIGReg and 10 for VICReg. On 200 fresh test episodes, mean noisy contact error at these weights was 42.37% and 46.14%, respectively. All four paired intervals comparing weights 30 and 100 with 10 included zero. See [Table 8 and seed-level estimates](extension/pusht/boundary_summary.csv).

## Version 4

The [Push-T follow-up](extension/pusht/README.md) covers 40 training runs. It compares 140 and 560 training episodes, 600 and 3,000 updates, and three regularization weights. Both methods selected weight 10 on validation data. On 200 new test episodes, mean noisy contact error was 43.94% for SIGReg and 46.73% for VICReg, compared with 47.59% for constant non-contact predictions. Both paired intervals against the constant classifier included zero. See [Table 7 results](extension/pusht/summary.csv) and [paired changes](extension/pusht/changes.csv).

## Earlier experiments

Selected World A–C contrasts cover 20 seeds. [Seed-level results](extension/seeds.csv) and [paired comparisons](extension/effects.csv) distinguish the pooled estimates from the added seeds. In World B, nine-step predictions yielded 3.03% mean contact error versus 0.545% with energy-matched isotropic noise. In the original short Push-T experiment, neither noisy image probe beat the constant baseline on average. The five image runs per method share a single set of episodes.

Yoshito Katayama conceived and directed the study, proposed the connection to dynamical systems reconstruction, and directed the follow-up investigations into training horizon, prediction errors, seed variation and image inputs. The paper details author contributions and AI assistance on page 19.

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
