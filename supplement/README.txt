Reproduction files for Noise Stability of Discrete Modes in Gaussian-Regularized JEPA World Models
Run from this directory with Python 3.13. Install the packages in code/requirements.txt.
The original source and raw runs are from https://github.com/NeezaKatayama/jepa-noise-floor/tree/86d4083cf3682fba9bd8ad585580f367273d1919
The original code is distributed under code/LICENSE. c*.jsonl = World A, b*.jsonl = World B, d*.jsonl = World C.
touch_ablation.jsonl contains the paired control and masked runs for World B.
1. python analysis.py
   Recompute contrasts.csv (matched seeds 0-4, percentile intervals, sign tests) and projections.csv (population illustration).
2. python summarize.py
   Summarize the five saved PCA/probe runs. Entries in pca0.json through pca4.json contain error proportions, ordered eigenvalues and squared alignments.
3. python plot.py
   Render the representation diagnostic as figures/fig5.pdf (Figure 2 in the paper).
4. Optional full retraining on CPU. Each run replaces the corresponding pca file. Then repeat steps 2-3.
   python code/modes.py 0
   python code/modes.py 1
   python code/modes.py 2
   python code/modes.py 3
   python code/modes.py 4
Floating-point reproducibility may depend on hardware and software. The PC sign has no effect on squared alignment.
For the Lorenz-63 training interventions see lorenz/README.txt.
