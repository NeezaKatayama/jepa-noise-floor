# Does a Gaussian Latent Blur Contact?

Code and results for the preprint *Does a Gaussian Latent Blur Contact? Noise Robustness of Discrete Modes in JEPA World Models* (Yoshito Katayama, 2026).

If the latent of a JEPA world model is exactly isotropic Gaussian and is read through Gaussian noise of scale τ, no encoder or decoder can identify a binary mode with an error below a floor that does not depend on the latent dimension. For balanced modes the floor is arctan(τ)/π. The experiments test when trained encoders approach this floor and when they escape it.

## Setup

    pip install -r requirements.txt

A CPU is enough. Everything takes about two hours on two cores.

## Reproduce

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

The author reports that Claude (Anthropic) was used only to translate the original manuscript into English. The earlier statement attributing the study code to Claude was incorrect. Codex assisted with subsequent revisions to the manuscript and this README and wrote and ran the additional Appendix A experiment using the existing training code.
