import json

import numpy as np
import pytest
import torch

from wbjtt.data import IMAGE_SIZE, Waterbirds, load_metadata, train_group_counts
from wbjtt.train import parse_args, run


def test_dataset_items(tiny_root):
    meta = load_metadata(tiny_root)
    assert train_group_counts(meta).tolist() == [2, 2, 2, 2]
    noisy = 1 - meta.loc[meta["split"] == 0, "y"].to_numpy()
    ds = Waterbirds(tiny_root, meta, "train", labels=noisy)
    image, label, group, index = ds[5]
    assert image.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert label == noisy[5] and group == 2 and index == 5


def _args(root, out, *extra):
    return parse_args(["--data-root", str(root), "--out", str(out), "--epochs", "2",
                       "--batch-size", "4", "--num-workers", "0", "--device", "cpu",
                       "--no-pretrained", *extra])


def test_erm_run_writes_outputs(tiny_root, tmp_path):
    out = tmp_path / "run"
    summary = run(_args(tiny_root, out, "--noise-rate", "0.25"))
    assert summary["n_flipped"] == 2
    assert len((out / "log.jsonl").read_text().splitlines()) == 2
    assert (out / "best.pt").exists()
    labels = np.load(out / "train_labels.npz")
    assert labels["is_flipped"].sum() == 2
    assert set(json.loads((out / "summary.json").read_text())["test"]["group_acc"]) == {
        "landbird_land", "landbird_water", "waterbird_land", "waterbird_water"}


# Accelerators matter here: a checkpoint loaded onto them must still restore the CPU loader RNG.
_DEVICES = ["cpu"] + [d for d, ok in (("cuda", torch.cuda.is_available()),
                                      ("mps", torch.backends.mps.is_available())) if ok]


@pytest.mark.parametrize("device", _DEVICES)
def test_resume_continues_after_last_epoch(tiny_root, tmp_path, device):
    out = tmp_path / "run"
    run(_args(tiny_root, out, "--device", device))
    args = _args(tiny_root, out, "--resume", "--device", device)
    args.epochs = 3
    run(args)
    epochs = [json.loads(l)["epoch"] for l in (out / "log.jsonl").read_text().splitlines()]
    assert epochs == [0, 1, 2]
