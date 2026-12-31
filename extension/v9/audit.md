# Correction to the one-dimensional action distribution

The centered drift component is uniform on [−0.6, 0.6]. The earlier descriptions in v6 and v7 incorrectly gave [−0.3, 0.3]. The published v8 description is correct. The other component is uniform on [0.2, 0.8]. Each episode uses one draw from the equal mixture, then adds independent normal fluctuations with standard deviation 0.7 and clips the actions to [−1, 1].

The Git commits 352b620 (v6), d0fc063 (v7) and 23c9187 (v8) all contain the same env.py blob cec16a37401145bfef9bcf6f913a9ab3cfa643ba and train.py blob d6f6453b8247e7f848d1aa7dfa0d631272b5eddc. To check in the full repository, run git rev-parse with e.g. 352b620:env.py as the argument. The shared rollout function uses (2U−1) × 0.6 on the centered branch. The v6 compare.py, v7 world.py and v8 experiment.py draw via this function. The twenty-transition evaluation was introduced in v8.

Run python audit.py in extension/v9. The script reconstructs the drift and action sequence independently of the rollout function using the same generator draws. It asserts exact agreement for every action in all 60 split/seed combinations. The counterfactual replays the same initial states and fluctuations after narrowing only the centered component. The fourth and fifth columns below give contact counts, not model errors.

| Split | Horizon | N | Actual ±0.6 | Alternative ±0.3 |
|---|---:|---:|---:|---:|
| Train | 9 | 400000 | 123407 | 114182 |
| Train | 12 | 400000 | 134436 | 122886 |
| Original test | 9 | 80000 | 24396 | 22672 |
| Longer test | 9 | 80000 | 24505 | 22807 |
| Longer test | 15 | 80000 | 28834 | 26170 |
| Longer test | 20 | 80000 | 30986 | 27980 |

Training uses seed s+10, the original evaluation s+90000, and longer evaluation s+190000 for s=0,...,19. Each test count uses only the final 4000 of 12000 generated episodes per seed. The SHA-256 values in audit.csv cover the entire generated action tensor per seed and split. This checks the archived code and the deterministic reconstruction. It does not rely on access to original runtime traces.
