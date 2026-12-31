# Scope and analysis order

## Long-horizon comparison

The one-dimensional test was extended after the one-step and rollout results were known. A preliminary summary of the proposed comparison was available before this replay. The manuscript uses the new run logs exclusively for the added condition. The analysis is exploratory.

For seed s from 0 through 19, use the observed-input branch of the original controls protocol. Recreate 20,000 training episodes (seed 10 + s) and 12,000 nine-action episodes (90000 + s). Use the same model initialization, training windows, 3,000 updates and regularization draws as the ten-step rollout. Predict ten targets per update window. Each input is encoded from the observation at its own time. All models run freely from the initial observation at evaluation.

Fit the classifier and its scaling once on cases 4000 through 7999 of the short evaluation set, using zero-based indexing. Verify the original errors on cases 8000 through 11999. Fix the classifier and scaling. Evaluate steps 9, 15 and 20 on the last 4,000 of 12,000 length-20 episodes generated with seed 190000 + s. All three horizons share episodes. The comparison does not refit the new control on the long data or remove touch.

Use 100,000 paired bootstrap samples of 20 seeds with replacement. For pointwise means and paired differences use the original analysis seed 8100. For growth use 1010 as in the original follow-up. Use the 2.5th and 97.5th percentiles. These are exploratory intervals. Seed pairs are the sampling units. The twenty-step contrast controls the number of targets but changes both feedback and the gradient path. Detached training was evaluated only at step nine.

## Matched image comparison

Reuse the matched image study, with ten paired seeds per view. Verify the 60 model logs, nine rows and the interaction against the archived values. Evaluate the fixed command-only classifier with its ordinary loss and ordinary error on the same mixed-policy test windows. This baseline has one fit. Its score is descriptive. Table 2 reproduces Table 1 of [the matched study](https://doi.org/10.5281/zenodo.25839699). It is separate from the five-seed experiment with explicit geometric features.

## Earlier exploratory analysis of initial overlap

Having already seen the aggregate comparison on 300 starts, split those starts by **zero versus positive initial target overlap**. The split uses the initial configuration alone. Use the original four-step unrolled model, the two original scoring functions and the original bank of 16 options. Keep all five seeds, all starts and the same selected indices. Compare the endpoint coverage obtained under the coverage score with that under the contact score, and report the random-choice baseline. Use whole starts within each stratum and crossed seed resampling with 10,000 paired draws. Report each stratum's contribution to the overall difference with its observed weight. We also compare endpoint coverage against the initial value on the same starts. This comparison was added after inspecting the subgroup means. Both comparisons are descriptive and were not preregistered.

## New follow-ups

The data, questions and earlier results were known when these follow-ups were implemented. There was no preregistration. This is an account of their order.

1. The final-image probe uses the archived classification splits. It compares separately fitted classifiers with matched architecture, target definition, fitting budget and test windows. The two-frame and one-frame least-squares analyses are additional checks. The contrast is a paired difference in error reductions. Differences in conditioning, readout fit and transient contact can affect it.
2. We used the first four one-dimensional seeds in a compute-limited pilot. The original training must match each documented count before refitting. Only these four seeds have both replacements. No comparison combines four refits with a twenty-seed baseline.
3. The [DINOv2 study note](studies/dino_plan.txt) records the extension after seeing early output. We fixed the architecture and processing for both sets. The command-only model has one fit, treated as fixed in all seed draws. The same 400 test episodes are reused.
4. The [margin pilot](studies/scope.txt) followed an inspection of classifier sensitivity to restarts. It uses a separate split inside the readout set. No new penalty enters Tables 1–13. The exploratory results appear in Appendix C.
5. Both DINOv2 planning scores are post hoc tests on previously used starts. Success requires peak overlap strictly above 0.95. The [FetchPush protocol](studies/fetch_protocol.txt) documents a separate action-range pilot. We used balanced error because contacts were rare. This study has low precision and state inputs. The expert comparison reuses LeWorldModel embeddings and predictions with a different policy and time scale. Its supervised probes use grouped data. Their training split does not isolate the original pretraining data.
