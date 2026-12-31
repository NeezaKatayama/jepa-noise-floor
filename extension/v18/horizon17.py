"""Pair the additional forecasts with the published long tests and regenerate Figure 1."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "v13"
H = [9, 15, 20]
SEEDS = range(20)
METHODS = ["one", "observed", "roll", "oneBlind", "rollBlind",
           "supervised", "dense9", "dense10"]
PAIRED = np.random.default_rng(8100).integers(20, size=(100000, 20))
GROWTH = np.random.default_rng(1010).integers(20, size=(100000, 20))


def fmt(x, places=3):
    return str(Decimal(str(round(float(x), 8))).quantize(Decimal(10)**-places,
                                                        rounding=ROUND_HALF_UP))


def write_table(path, columns, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        w.writerows(rows)


def read_counts(directory, out):
    v13 = np.genfromtxt(BASE / "counts.csv", names=True, delimiter=",", dtype=int)
    np.testing.assert_array_equal(v13["seed"], list(SEEDS))
    new = []
    for s in SEEDS:
        r = json.loads((directory / f"seed-{s}.json").read_text())
        old = json.loads((BASE / "results" / f"observed-{s}.json").read_text())
        assert r["seed"] == old["seed"] == s and r["n"] == old["n"] == 4000
        assert r["short9"] == old["errors"] == v13["observed"][s], (s, r["short9"], old)
        assert r["loss"] == old["loss"], (s, r["loss"], old["loss"])
        for h in H:
            key = f"positive{h}"
            assert r[key] == v13[f"one_{key}"][s] == v13[f"roll_{key}"][s]
            assert 0 <= r[f"fixed{h}"] <= r["n"]
        new.append(r)
    print("All 20 original nine-step error counts and training losses reproduced.")
    assert sum(r["short9"] for r in new) == 2268
    matrix = {k: np.column_stack([v13[f"{k}_fixed{h}"] for h in H])
              for k in METHODS if k != "observed"}
    matrix["observed"] = np.array([[r[f"fixed{h}"] for h in H] for r in new])
    fields = ["seed", "n", "short9"] + [f"positive{h}" for h in H]
    write_table(out / "observed_input_20step.csv",
                fields + [f"{k}_fixed{h}" for k in METHODS[:3] for h in H],
                [[r[c] for c in fields] + [x for k in METHODS[:3] for x in matrix[k][s]]
                 for s, r in enumerate(new)])
    return matrix


def summarize(matrix, out):
    stats = []
    for k in METHODS[:3]:
        x = matrix[k]
        print(k, x.sum(axis=0), x.mean(axis=0)/40)
    for first, second in [("observed", "roll"), ("one", "roll"), ("observed", "one")]:
        d = matrix[first] - matrix[second]
        for i, label in enumerate([*H, "growth_9_to_20"]):
            delta = d[:, i] if i < 3 else d[:, 2] - d[:, 0]
            ix = PAIRED if i < 3 else GROWTH
            lo, hi = np.quantile(delta[ix].mean(1)/40, [.025, .975])
            row = [first, second, label, *[round(v, 8) for v in (delta.mean()/40, lo, hi)],
                   int((delta > 0).sum()), int((delta == 0).sum())]
            stats.append(row)
            print(*row)
    write_table(out / "contrasts17.csv",
                "first second horizon difference_pp low_pp high_pp positive_seeds ties".split(),
                stats)


def typeset(matrix, out):
    data = ["One-step JEPA", "Ten observed inputs", "Ten-step rollout", "One step, no touch",
            "Rollout, no touch", "Terminal label", "Dense 9", "Dense 10"]
    with (BASE / "labels.csv").open() as f:
        audit = list(csv.DictReader(f))
    lines = [r"\begin{tabular}{lrrrr}\toprule Training & Labels & Step 9 & Step 15 & Step 20\\\midrule"]
    for k, label in zip(METHODS, data):
        key = {"supervised": "terminal", "dense9": "dense9", "dense10": "dense10"}.get(k, "fixed_readout")
        n, = {int(r[key]) for r in audit}
        if k in ("oneBlind", "supervised"):
            lines.append(r"\midrule")
        cells = [label, f"{n:,}"] + [fmt(v) for v in matrix[k].mean(axis=0)/40]
        lines.append(" & ".join(cells) + r"\\")
    lines.append(r"\bottomrule\end{tabular}")
    (out / "supervision.tex").write_text("\n".join(lines) + "\n")


def plot(matrix, out):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.64), sharey=True)
    fig.subplots_adjust(left=.077, right=.994, bottom=.19, top=.795, wspace=.115)
    style = [
        ("one", "One step", "#365478", "o", "-"),
        ("observed", "Ten observed inputs", "#A54510", "^", "--"),
        ("roll", "Ten-step rollout", "#006E5C", "s", "-"),
    ]
    for a, suffix, title in zip(axes, ["", "Blind"], ["A   With touch", "B   Without touch"]):
        for key, label, color, marker, line in style:
            if suffix and key == "observed":
                continue
            x = matrix[key + suffix]
            means = x.mean(axis=0)/40
            low, high = np.quantile(x[PAIRED].mean(axis=1)/40, [.025, .975], axis=0)
            # Displace only the two nearly overlapping series, never the error values.
            shift = 0 if suffix else {"one": .25, "observed": -.25}.get(key, 0)
            a.errorbar(np.array(H) + shift, means, yerr=[means-low, high-means], color=color, lw=1.55,
                       elinewidth=1, capsize=2.5, marker=marker, ms=5 if marker == "o" else 4,
                       markerfacecolor="white" if key == "one" else color,
                       ls=line, label=label)
            offset = {"one": -1.2, "observed": 1.28}.get(key, 0) if not suffix else 0
            a.annotate(fmt(means[-1], 2) + "%", xy=(20+shift, means[-1]),
                       xytext=(21.17 if offset else 20.59, means[-1]+offset),
                       arrowprops=dict(arrowstyle="-", color=color, lw=.8) if offset else None,
                       size=8, color=color, weight="bold", va="center", ha="left")
        a.set_title(title, loc="left", fontsize=9, weight="bold", pad=3)
        a.set(xlim=(8, 24.25), ylim=(0, 17), xticks=H, yticks=[0, 4, 8, 12, 16])
        a.spines[["top", "right"]].set_visible(False)
        a.set_xlabel("Forecast horizon (actions)", size=8, labelpad=2)
        a.tick_params(labelsize=8, length=3)
        a.set_axisbelow(True)
        a.grid(axis="y", color="#D7DDE3", linewidth=.6)
    axes[0].set_ylabel("Contact error (%)", size=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(.50, 1.005), frameon=False, fontsize=8.5)
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures/transfer.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "observed")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    counts = read_counts(args.input, args.out)
    summarize(counts, args.out)
    typeset(counts, args.out)
    plot(counts, args.out)
