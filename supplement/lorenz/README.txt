Lorenz-63 training interventions, World C
Run these commands from this directory, with Python 3.13 and dependencies in requirements.txt.
Model and data generation: https://github.com/NeezaKatayama/jepa-noise-floor/tree/86d4083cf3682fba9bd8ad585580f367273d1919
exp_l.py is the original program. d0.jsonl and d1.jsonl are the original archived results; the analysis selects d=16, SIGReg weight 1 and seed IDs 0 to 4. The original MIT license applies to the original code.

python check.py
python report.py

report.py uses only 25 new fits for the paired analysis. It checks label frequency benchmarks for equality across conditions for every seed. replication.csv compares archived values with fresh fits and documents numerical differences. It writes metrics.csv, effects.csv and the figure. The two primary conditional comparisons are roll minus roll_stop, and roll_stop minus clean_stop. Lower Dstsp and DH are better. The sign tests are two-sided and exploratory. Percentile bootstrap intervals enumerate all 3125 ordered resamples of paired seeds. The same simulated training trajectories were used in all fits.

Optional retraining (replaces the result JSON files):
python experiment.py clean_stop 0 1 2 3 4
python experiment.py roll_stop 0 1 2 3 4
python experiment.py clean 0 1 2 3 4
python experiment.py one 0 1 2 3 4
python experiment.py roll 0 1 2 3 4
python report.py

clean: use each observed encoding as the input, with encoder gradients.
clean_stop: as above but cut input gradients for transitions 2 through 10.
roll_stop: use previous predictions as inputs with the same gradient cut.
roll: previous predictions as inputs, with full backpropagation through time.
All ten-step conditions retain gradients through every encoded target, the first input and both regularization endpoints. "Clean" means observed rather than predicted; the observation model still includes sensor noise. The network is deterministic at evaluation aside from the seeded inputs. Chaotic rollouts may vary across software and hardware. Use the provided records to reproduce the published summaries.
