# Evaluation on new episodes

The sampling and analysis [protocol](protocol.md) was [committed before generation](https://github.com/NeezaKatayama/jepa-noise-floor/commit/69a9c4233f8795ded4a9dc9e4b80458022f87e9a) after the initial results were known. This tests generalization to new episodes from the same policy. The twenty fitted models are the same. No weights or hyperparameters were chosen using the new episodes. Yoshito Katayama requested evidence on RGB beyond commands alone. Codex proposed and implemented this follow-up, ran it and drafted the reporting.

Extract JEPA_v18_holdout.zip alongside JEPA_v18_reproduction.zip in the same directory. From extension/v18/holdout run the command below for the complete paired reanalysis. Only NumPy is required.

    python report.py

[scores.npz](scores.npz) contains all 800 reset seeds and lengths, executed actions, labels and the logits for each valid test window. The positive class is contact at any point in the eighth control. The sign cutoff is strictly above zero. The procedure aggregates mistakes within each episode and uses identical bootstrap indices across methods. The first three rows in [estimates.csv](estimates.csv) have error percentages in the first and second columns after the comparison name. The last row uses reductions in points. All contrasts use first minus second, without rounding the components. No episodes are shared with the initial test, and no separate training replication is implied.

For model replay, follow the [feature guide](../studies/README.md) through the DINOv2 projection step. Use the same shell with ref, features, vit and device defined. Run these commands from this directory.

    tmpdir=$(mktemp -d)
    python sample.py "$vit" "$tmpdir/new.npz" "$device"
    python evaluate.py "$ref" "$features" "$tmpdir/new.npz"
    python report.py

The sampling script renders each newly sampled image without a crop and uses the same frozen training basis. To avoid distributing large image and feature caches, only the pooled error inputs and per-window scores are archived. The evaluation script rebuilds the original readouts on the previous fitting data and checks the episode-level confusion counts against the old test split before scoring each new comparison. Use a clean extraction for replay. Differences in numerical libraries or accelerators can affect exact replay.
