# Prospective check on new Push-T starts

The initial comparisons in commit aaacf0bcde95c62f62a49351c735df2aacec2ad7 are known. Before generating any additional evaluation data, freeze all 20 DINOv2 adapters, all fresh observed-input transitions, training PCA and the original classifier fitting procedure. Reproduce the old counts for each classifier on the previous 400 episodes. Fit nothing on the new data. No changes to models, seeds, preprocessing or decision thresholds. This is a check on new episodes only, conditional on the same training and fitting splits. This protocol is a dated repository record, without an external preregistration.

Generate exactly 800 new mixed-policy starts, using reset and action seeds 4900000 through 4900799. Use the original 16-control protocol and all valid eight-control windows through native termination. For each contrast divide paired mistake counts by the total number of valid windows. Use 10,000 paired percentile draws over whole episodes and seeds with separate random streams. Recompute any varying denominator. Keep the command classifier fixed across seeds.

Report the following comparisons regardless of the signs.

1. Primary. Observed minus unrolled encoder training in eight-step contact error after replacement.
2. Secondary. Commands alone minus unrolled after replacement. Also compare observed minus unrolled using real final images. Subtract this latter difference from the primary contrast.
3. Keep the 800 new episodes separate from all 400 original test episodes. No changes to the original study estimates.
