import math

import numpy as np
from matplotlib.figure import Figure

from wbjtt.jtt import main as jtt_main
from wbjtt.metrics import GROUP_NAMES
from wbjtt.report import Run, break_even_up_weight, group_table, main, waterbird_label_share
from wbjtt.train import parse_args, run

COMMON = ["--batch-size", "4", "--num-workers", "0", "--device", "cpu", "--no-pretrained"]


def _summary_run(noise, group_acc, up_weight=None):
    config = {"noise_rate": noise, "lr": 1e-3, "weight_decay": 1e-4}
    ident = None if up_weight is None else {"up_weight": up_weight}
    summary = {"test": {"group_acc": dict(zip(GROUP_NAMES, group_acc))}}
    return Run("r", config, summary, [], np.zeros(0), ident, None)


def test_group_table_averages_seeds_per_method_and_noise():
    runs = [_summary_run(0.0, [0.9, 0.5, 0.6, 0.8]), _summary_run(0.0, [0.7, 0.5, 0.6, 0.8]),
            _summary_run(0.05, [0.1, 0.6, 0.9, 0.4], up_weight=100),
            _summary_run(0.05, [0.8, 0.7, 0.7, 0.9])]
    rows = [line.removesuffix(r" \\").split(" & ") for line in group_table(runs).splitlines()
            if line.endswith(r"\\")]
    assert rows == [
        ["Noise", "Method", "LB-land", "LB-water", "WB-land", "WB-water"],
        [r"0\%", "ERM", r"80.0 $\pm$ 14.1", r"50.0 $\pm$ 0.0", r"60.0 $\pm$ 0.0", r"80.0 $\pm$ 0.0"],
        [r"5\%", "ERM", "80.0", "70.0", "70.0", "90.0"],
        ["", r"JTT, $\lambda=100$", "10.0", "60.0", "90.0", "40.0"]]


def test_landbird_land_label_balance():
    # Landbird-on-land at 5% noise, seed 0: 171 labelled waterbird (169 in E), 3327 not (3 in E).
    counts = (171, 169, 3327, 3)
    assert math.isclose(waterbird_label_share(counts, 100), 17071 / (17071 + 3627))
    assert math.isclose(break_even_up_weight(counts), (3327 - 171) / (169 - 3))
    assert break_even_up_weight((0, 0, 3498, 4)) == math.inf


def test_report_writes_tables_and_figures(tiny_root, tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    data = ["--data-root", str(tiny_root), "--epochs", "2", "--noise-rate", "0.25"]
    for seed, name in ((0, "erm"), (1, "erm_seed1")):
        run(parse_args([*data, "--out", str(runs / name), "--seed", str(seed), "--lr", "1e-3",
                        "--weight-decay", "1e-4", *COMMON]))
    run(parse_args([*data, "--out", str(runs / "id"), "--save-epochs", "0", *COMMON]))
    jtt_main(["--erm-run", str(runs / "id"), "--id-epoch", "0", "--up-weight", "5",
              "--out", str(runs / "jtt"), "--epochs", "2", *COMMON])

    legends = []
    figure_legend = Figure.legend

    def recording_legend(self, handles, labels, **kw):
        legends.append(list(labels))
        return figure_legend(self, handles, labels, **kw)

    monkeypatch.setattr(Figure, "legend", recording_legend)

    out = tmp_path / "report"
    main(["--runs", str(runs), "--data-root", str(tiny_root), "--out", str(out)])
    rows = [line.split(" & ")[0] for line in (out / "table_results.tex").read_text().splitlines()
            if line.endswith(r"\\") and "&" in line][2:]
    assert rows == ["ERM", r"ERM, strong $\ell_2$", r"JTT, $\lambda=5$"]
    # Seeds of a method share one legend entry; curves.pdf leaves out JTT with a non-paper lambda.
    assert legends == [["ERM", r"ERM, strong $\ell_2$"]]
    assert r"25\%" in (out / "table_identification.tex").read_text()
    assert r"JTT, $\lambda=5$" in (out / "table_groups.tex").read_text()
    assert (out / "curves.pdf").stat().st_size > 0 and (out / "noise.pdf").stat().st_size > 0

    # Run directories can also be named directly, which selects a subset.
    main(["--runs", str(runs / "erm"), str(runs / "jtt"), "--data-root", str(tiny_root),
          "--out", str(out)])
    rows = [line.split(" & ")[0] for line in (out / "table_results.tex").read_text().splitlines()
            if line.endswith(r"\\") and "&" in line][2:]
    assert rows == ["ERM", r"JTT, $\lambda=5$"]
