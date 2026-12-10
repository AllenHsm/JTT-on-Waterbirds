import json

import numpy as np

from wbjtt.jtt import main as jtt_main
from wbjtt.train import parse_args, run

COMMON = ["--batch-size", "4", "--num-workers", "0", "--device", "cpu", "--no-pretrained"]


def test_erm_saves_identification_checkpoint(tiny_root, tmp_path):
    out = tmp_path / "erm"
    run(parse_args(["--data-root", str(tiny_root), "--out", str(out), "--epochs", "2",
                    "--save-epochs", "0", *COMMON]))
    assert (out / "epoch0.pt").exists() and not (out / "epoch1.pt").exists()


def test_jtt_upsamples_error_set_with_inherited_noise(tiny_root, tmp_path):
    erm = tmp_path / "erm"
    run(parse_args(["--data-root", str(tiny_root), "--out", str(erm), "--epochs", "1",
                    "--noise-rate", "0.25", "--seed", "7", "--save-epochs", "0", *COMMON]))
    out = tmp_path / "jtt"
    # A conflicting --noise-rate must be overridden by the ERM run's value.
    jtt_main(["--erm-run", str(erm), "--id-epoch", "0", "--up-weight", "3",
              "--out", str(out), "--epochs", "1", "--noise-rate", "0.0", *COMMON])

    report = json.loads((out / "identification.json").read_text())
    errors = np.load(out / "error_set.npy")
    assert report["n_errors"] == len(errors) and report["n_flipped"] == 2
    erm_labels, jtt_labels = np.load(erm / "train_labels.npz"), np.load(out / "train_labels.npz")
    assert (erm_labels["noisy"] == jtt_labels["noisy"]).all()
    assert sum(n for n, _ in report["clean_selected_by_group"].values()) + \
        report["n_errors_flipped"] == report["n_errors"]
    train_n = json.loads((out / "log.jsonl").read_text().splitlines()[0])["train"]["n"]
    assert train_n == 8 + 3 * len(errors)
