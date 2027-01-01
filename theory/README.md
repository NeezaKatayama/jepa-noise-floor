# Noise Stability of Discrete Modes in Gaussian-Regularized JEPA World Models

Yoshito Katayama · [Paper](main.pdf) · [Zenodo](https://doi.org/10.5281/zenodo.25855244) · [Reproduction archive](JEPA_theory_reproduction.zip)

How reliably can a decoder recover a binary mode from a noisy Gaussian representation? The paper applies Borell's noise-stability theorem to obtain a dimension-independent error bound. For balanced modes, a standard Gaussian latent and independent isotropic Gaussian noise of scale τ, the minimum error is arctan(τ)/π. The experiments examine how learned representations depart from these assumptions.

This standalone edition preserves the mathematical arguments, data, experiments and results of [the archived v5](https://doi.org/10.5281/zenodo.25831176). The original publication and its research history remain accessible there. The [companion empirical paper](../extension/v19/main.pdf) examines how rollout training affects forecasts with a replacement transition and has its [own DOI](https://doi.org/10.5281/zenodo.25853454).

## Manuscript and experiments

The [reproduction archive](JEPA_theory_reproduction.zip) contains the experiment code, per-seed results and manuscript source for this edition. Extract it into a separate directory to keep the original experiments together.

To build the paper from this directory with a LaTeX installation and BibTeX, run the following commands.

```sh
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Manuscript © 2026 Yoshito Katayama. All rights reserved.
