"""Rebuild the matched image table and audit the commands-only comparison."""
from pathlib import Path
import sys
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
VISUAL = HERE.parent / "v15"
sys.path.insert(0, str(VISUAL))
import summarize15 as vis
vis.BASE = VISUAL / "v15runs"


def main():
    with (VISUAL / "intervals15.csv").open() as f:
        saved = {(r["group"], r["metric"]): r for r in csv.DictReader(f)}
    with (VISUAL / "forecasts15.csv").open() as f:
        ref = {(r["view"], r["origin"], int(r["seed"]), r["setting"]): float(r["error_pct"])
               for r in csv.DictReader(f)}
    act = np.asarray(vis.load("action-mix")["ordinary"])
    command_error, _, _ = vis.check(act)
    assert command_error == ref["act-mix", "fixed", 0, "ordinary"] == 35.0
    assert act[2].sum() == 1826
    print("Command-only errors:", act[:2].sum(), "/ 3600")
    lines, reductions = [], {}
    columns = ["first", "second", "difference", "low", "high", "seeds", "positive"]

    def compare(group, metric, a, b):
        vis.contrast(group, metric, a, b, 100)
        r = saved[group, metric]
        vals = [float(r[k]) for k in columns]
        np.testing.assert_allclose(vis.intervals[-1][2:], vals, atol=5.1e-9, rtol=0)
        print(group, vals)
        return vals

    for setting, name in [("refit", "Fresh"), ("original", "Original"), ("white", "Whitened")]:
        if lines:
            lines.append(r"\midrule")
        for view, label in [("rgb", "Native RGB"), ("blur", "Averaged RGB"), ("masks", "Mask maps")]:
            matrices = []
            for arm, rows in zip(vis.ARMS, vis.batch("new-" + view, 10)):
                counts = np.asarray([r[setting]["ordinary"] for r in rows])
                assert counts.shape == (10, 3, 400) and np.all(counts[:, 2] == act[2])
                for s, c in enumerate(counts):
                    assert abs(vis.check(c)[0] - ref[view, arm, s, setting]) < 5.1e-9
                matrices.append(vis.errors(counts))
            a, b = matrices
            if setting == "refit":
                reductions[view] = a - b
            x, y, delta, low, high, n, wins = compare(view + "-" + setting, "error", a, b)
            lines.append(f"{name} & {label} & {x:.2f} & {y:.2f} & " +
                         f"${delta:.2f}\\;[{low:.2f},{high:.2f}]$ & {wins:.0f}/{n:.0f}" + r"\\")
    compare("masks-minus-rgb", "difference_in_reductions", reductions["masks"], reductions["rgb"])
    (HERE / "visualrows.tex").write_text("\n".join(lines + [r"\bottomrule", ""]))


if __name__ == "__main__":
    main()
