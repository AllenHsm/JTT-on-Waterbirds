"""Tables and figures for the report, read from finished run directories.
"""
import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from wbjtt.data import SPLITS, load_metadata
from wbjtt.metrics import GROUP_NAMES

PAPER_UP_WEIGHT = 100  # JTT paper, Waterbirds (Table 10)
_ERM_NAMES = {(1e-3, 1e-4): "ERM", (1e-5, 1.0): r"ERM, strong $\ell_2$"}
_LANDBIRD_LAND = GROUP_NAMES.index("landbird_land")
_GROUP_LABELS = {"landbird_land": "LB-land", "landbird_water": "LB-water",
                 "waterbird_land": "WB-land", "waterbird_water": "WB-water"}

# Checked with the dataviz palette validator on a light surface: the ERM colours are
# categorical slots, JTT is one blue ramp ordered by lambda.
_ERM_COLORS = {"ERM": "#eb6834", r"ERM, strong $\ell_2$": "#1baf7a"}
_JTT_COLORS = {5: "#86b6ef", 20: "#3987e5", 100: "#1c5cab"}
_INK, _MUTED, _GRID = "#0b0b0b", "#52514e", "#e4e3df"
_RC = {"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
       "font.size": 8, "axes.titlesize": 8, "pdf.fonttype": 42, "text.color": _INK,
       "axes.labelcolor": _INK, "xtick.color": _MUTED, "ytick.color": _MUTED}


@dataclass
class Run:
    name: str
    config: dict
    summary: dict
    log: list[dict]
    noisy: np.ndarray
    identification: dict | None
    errors: np.ndarray | None

    @property
    def noise(self) -> float:
        return float(self.config["noise_rate"])

    @property
    def up_weight(self) -> int | None:
        return None if self.identification is None else self.identification["up_weight"]

    @property
    def method(self) -> str:
        if self.up_weight is not None:
            return rf"JTT, $\lambda={self.up_weight}$"
        lr, wd = self.config["lr"], self.config["weight_decay"]
        return _ERM_NAMES.get((lr, wd), f"ERM, lr {lr:g}, wd {wd:g}")

    @property
    def color(self) -> str:
        if self.up_weight is not None:
            return _JTT_COLORS[self.up_weight]
        return _ERM_COLORS.get(self.method, _MUTED)

    def steps(self) -> np.ndarray:
        """SGD steps completed at the end of each logged epoch."""
        per_epoch = math.ceil(self.log[0]["train"]["n"] / self.config["batch_size"])
        return per_epoch * (np.array([r["epoch"] for r in self.log]) + 1)


def load_runs(paths: list[Path]) -> list[Run]:
    dirs = []
    for p in map(Path, paths):
        dirs += [p] if (p / "summary.json").exists() else sorted(
            d for d in p.iterdir() if (d / "summary.json").exists())
    runs = []
    for d in dirs:
        ident = d / "identification.json"
        runs.append(Run(
            name=d.name,
            config=json.loads((d / "config.json").read_text()),
            summary=json.loads((d / "summary.json").read_text()),
            log=[json.loads(line) for line in (d / "log.jsonl").read_text().splitlines()],
            noisy=np.load(d / "train_labels.npz")["noisy"],
            identification=json.loads(ident.read_text()) if ident.exists() else None,
            errors=np.load(d / "error_set.npy") if ident.exists() else None))
    return runs


def _order(run: Run) -> tuple:
    # ERM settings first, then JTT from the paper's lambda down.
    if run.up_weight is not None:
        return (1, -run.up_weight)
    names = list(_ERM_NAMES.values())
    return (0, names.index(run.method) if run.method in names else len(names))


def _methods(runs: list[Run]) -> list[str]:
    return [r.method for r in sorted({r.method: r for r in runs}.values(), key=_order)]


def _cell(values: list[float]) -> str:
    if not values:
        return "--"
    v = 100 * np.asarray(values)
    return f"{v.mean():.1f}" if len(v) == 1 else rf"{v.mean():.1f} $\pm$ {v.std(ddof=1):.1f}"


def _noise_label(noise: float) -> str:
    return rf"{100 * noise:g}\%"


def results_table(runs: list[Run]) -> str:
    """Test worst-group and train-weighted average accuracy, methods by noise rate."""
    noises = sorted({r.noise for r in runs})
    tests = defaultdict(list)
    for r in runs:
        tests[r.method, r.noise].append(r.summary["test"])
    lines = [rf"\begin{{tabular}}{{l{'cc' * len(noises)}}}", r"\toprule",
             " & ".join(["", *(rf"\multicolumn{{2}}{{c}}{{{_noise_label(n)} noise}}"
                               for n in noises)]) + r" \\",
             "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(noises))),
             "Method" + " & Worst & Avg" * len(noises) + r" \\", r"\midrule"]
    for m in _methods(runs):
        cells = [_cell([t[key] for t in tests[m, n]])
                 for n in noises for key in ("worst_group_acc", "weighted_acc")]
        lines.append(" & ".join([m, *cells]) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def group_table(runs: list[Run]) -> str:
    """Test accuracy of every group, one row per noise rate and method."""
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             " & ".join(["Noise", "Method", *(_GROUP_LABELS[g] for g in GROUP_NAMES)]) + r" \\"]
    for noise in sorted({r.noise for r in runs}):
        lines.append(r"\midrule")
        members = [r for r in runs if r.noise == noise]
        for i, m in enumerate(_methods(members)):
            accs = [r.summary["test"]["group_acc"] for r in members if r.method == m]
            cells = [_cell([a[g] for a in accs]) for g in GROUP_NAMES]
            lines.append(" & ".join([_noise_label(noise) if i == 0 else "", m, *cells]) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def landbird_land_counts(run: Run, groups: np.ndarray) -> tuple[int, int, int, int]:
    """Landbird-on-land examples labelled waterbird (all, in E) and landbird (all, in E)."""
    is_group = groups == _LANDBIRD_LAND
    in_errors = np.zeros(len(groups), dtype=bool)
    in_errors[run.errors] = True
    is_wrong = run.noisy == 1
    return tuple(int(x.sum()) for x in (is_group & is_wrong, is_group & is_wrong & in_errors,
                                        is_group & ~is_wrong, is_group & ~is_wrong & in_errors))


def waterbird_label_share(counts: tuple[int, int, int, int], up_weight: int) -> float:
    """Share of landbird-on-land copies in a stage-2 epoch that are labelled waterbird."""
    wrong, wrong_e, right, right_e = counts
    n_wrong, n_right = wrong + up_weight * wrong_e, right + up_weight * right_e
    return n_wrong / (n_wrong + n_right)


def break_even_up_weight(counts: tuple[int, int, int, int]) -> float:
    """Up-weight above which waterbird labels outnumber landbird ones on landbird-on-land."""
    wrong, wrong_e, right, right_e = counts
    return (right - wrong) / (wrong_e - right_e) if wrong_e > right_e else math.inf


def identification_table(runs: list[Run], groups: np.ndarray) -> str:
    """One row per identification run: error set, flips caught, minority recall, label balance."""
    by_source = {}
    for r in (r for r in runs if r.identification is not None):
        first = by_source.setdefault(r.identification["erm_run"], r)
        assert np.array_equal(first.errors, r.errors), f"{r.name}: error set differs from {first.name}"
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"Noise & $|E|$ & Flips in $E$ & Flipped share & WB-land & LB-water"
             rf" & LB-land as WB ($\lambda={PAPER_UP_WEIGHT}$) & Break-even $\lambda$ \\",
             r"\midrule"]
    for r in sorted(by_source.values(), key=lambda r: (r.noise, r.config["seed"])):
        ident = r.identification
        clean = ident["clean_selected_by_group"]
        counts = landbird_land_counts(r, groups)
        break_even = break_even_up_weight(counts)
        lines.append(" & ".join([
            _noise_label(r.noise), str(ident["n_errors"]),
            f"{ident['n_errors_flipped']}/{ident['n_flipped']}",
            rf"{100 * ident['n_errors_flipped'] / ident['n_errors']:.0f}\%",
            "/".join(map(str, clean["waterbird_land"])), "/".join(map(str, clean["landbird_water"])),
            rf"{100 * waterbird_label_share(counts, PAPER_UP_WEIGHT):.0f}\%",
            "--" if math.isinf(break_even) else f"{break_even:.0f}"]) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(_MUTED)
    ax.grid(axis="y", color=_GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_curves(runs: list[Run], path: Path, max_steps: int = 25_000) -> None:
    """Validation WGA and training loss against SGD steps, for ERM and the paper's JTT."""
    shown = sorted((r for r in runs if r.up_weight in (None, PAPER_UP_WEIGHT)), key=_order)
    noises = sorted({r.noise for r in shown})
    fig, axes = plt.subplots(2, len(noises), sharex=True, sharey="row",
                             figsize=(5.5, 3.3), squeeze=False)
    for col, noise in enumerate(noises):
        top, bottom = axes[0, col], axes[1, col]
        for r in (r for r in shown if r.noise == noise):
            k, keep = r.steps() / 1000, r.steps() <= max_steps
            wga = 100 * np.array([row["val"]["worst_group_acc"] for row in r.log])
            loss = np.array([row["train"]["loss"] for row in r.log])
            top.plot(k[keep], wga[keep], color=r.color, lw=1.2, label=r.method)
            bottom.plot(k[keep], loss[keep], color=r.color, lw=1.2)
            best = [row["epoch"] for row in r.log].index(r.summary["best_epoch"])
            if keep[best]:
                top.plot(k[best], wga[best], "o", ms=4.5, color=r.color, mec="white", mew=0.8)
        top.set_title(f"{100 * noise:g}% noise")
        bottom.set_xlabel("SGD steps (thousands)")
        for ax in (top, bottom):
            _style(ax)
    axes[0, 0].set_ylabel("Val. worst-group acc. (%)")
    axes[1, 0].set_ylabel("Training loss")
    # Every seed draws its own line, but each method gets one legend entry.
    entries = dict(zip(*reversed(axes[0, 0].get_legend_handles_labels())))
    fig.legend(list(entries.values()), list(entries), loc="upper center", ncol=len(entries),
               frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)


def _spread(ys: list[float], gap: float) -> list[float]:
    """Nudge label positions apart (keeping their order) so none are closer than `gap`."""
    order = np.argsort(ys)
    placed = np.array(ys, dtype=float)
    for prev, cur in zip(order, order[1:]):
        placed[cur] = max(placed[cur], placed[prev] + gap)
    return placed.tolist()


def plot_noise(runs: list[Run], path: Path) -> None:
    """Test worst-group accuracy against noise rate, one line per method (mean +- std over seeds)."""
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    ends = []
    for m in _methods(runs):
        members = [r for r in runs if r.method == m]
        noises = sorted({r.noise for r in members})
        values = [[100 * r.summary["test"]["worst_group_acc"] for r in members if r.noise == n]
                  for n in noises]
        x, y = 100 * np.array(noises), np.array([np.mean(v) for v in values])
        ax.plot(x, y, color=members[0].color, lw=1.4, marker="o", ms=5, mec="white", mew=0.8,
                label=m)
        if any(len(v) > 1 for v in values):
            err = [np.std(v, ddof=1) if len(v) > 1 else 0.0 for v in values]
            ax.errorbar(x, y, yerr=err, fmt="none", ecolor=members[0].color, lw=1, capsize=2)
        ends.append((x[-1], y[-1], m))
    for (x, y, m), label_y in zip(ends, _spread([e[1] for e in ends], gap=7)):
        ax.annotate(m, (x, y), xytext=(x + 0.6, label_y), va="center", color=_INK,
                    annotation_clip=False)
    ax.set_xticks(sorted({100 * r.noise for r in runs}))
    ax.set_xlim(right=ax.get_xlim()[1] + 3.5)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Training-label noise (%)")
    ax.set_ylabel("Test worst-group acc. (%)")
    _style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=len(ends), frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, nargs="+", required=True,
                   help="run directories, or directories containing them")
    p.add_argument("--data-root", type=Path, required=True,
                   help="directory containing metadata.csv, for training-set groups")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    runs = load_runs(args.runs)
    if not runs:
        raise SystemExit(f"no run directories with summary.json in {', '.join(map(str, args.runs))}")
    meta = load_metadata(args.data_root)
    groups = meta.loc[meta["split"] == SPLITS["train"], "group"].to_numpy()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "table_results.tex").write_text(results_table(runs))
    (args.out / "table_identification.tex").write_text(identification_table(runs, groups))
    (args.out / "table_groups.tex").write_text(group_table(runs))
    with plt.rc_context(_RC):
        plot_curves(runs, args.out / "curves.pdf")
        plot_noise(runs, args.out / "noise.pdf")


if __name__ == "__main__":
    main()
