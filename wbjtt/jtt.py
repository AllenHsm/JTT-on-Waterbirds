import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from wbjtt.data import Waterbirds, load_metadata
from wbjtt.metrics import GROUP_NAMES
from wbjtt.train import build_model, parse_args, pick_device, predict, run

_INHERITED = ("data_root", "noise_rate", "seed", "noise_seed")

def identify(
    erm_run: Path,
    data_root: Path,
    id_epoch: int,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> tuple[np.ndarray, dict]:
    """Return error indices at `id_epoch` and a JSON-serializable summary report."""
    with np.load(erm_run / "train_labels.npz") as labels:
        noisy, is_flipped = labels["noisy"], labels["is_flipped"]

    train_set = Waterbirds(data_root, load_metadata(data_root), "train", labels=noisy)
    loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    model = build_model(is_pretrained=False).to(device)
    state_dict = torch.load(
        erm_run / f"epoch{id_epoch}.pt", map_location=device, weights_only=True
    )
    model.load_state_dict(state_dict)

    preds, observed, groups = predict(model, loader, device)
    assert np.array_equal(observed, noisy)

    is_error = preds != observed
    is_clean = ~is_flipped
    errors = np.flatnonzero(is_error)

    report = {
        "n_errors": int(len(errors)),
        "n_flipped": int(is_flipped.sum()),
        "n_errors_flipped": int((is_error & is_flipped).sum()),
        # [selected, total] clean examples per group.
        "clean_selected_by_group": {
            name: [
                int((is_error & is_clean & (groups == g)).sum()),
                int((is_clean & (groups == g)).sum()),
            ]
            for g, name in enumerate(GROUP_NAMES)
        },
    }
    return errors, report


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="Other options are passed to wbjtt.train.",
    )
    p.add_argument("--erm-run", type=Path, required=True)
    p.add_argument("--id-epoch", type=int, default=60)
    p.add_argument("--up-weight", type=int, default=100)
    jtt_args, rest = p.parse_known_args(argv)

    config = json.loads((jtt_args.erm_run / "config.json").read_text())
    inherited = [
        x for k in _INHERITED for x in (f"--{k.replace('_', '-')}", str(config[k]))
    ]
    # Inherited values come last so they win over anything in `rest`.
    args = parse_args(rest + inherited)

    errors, report = identify(
        erm_run=jtt_args.erm_run,
        data_root=Path(config["data_root"]),
        id_epoch=jtt_args.id_epoch,
        device=pick_device(args.device),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    report.update(
        erm_run=str(jtt_args.erm_run),
        id_epoch=jtt_args.id_epoch,
        up_weight=jtt_args.up_weight,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "error_set.npy", errors)

    report_json = json.dumps(report, indent=2)
    (args.out / "identification.json").write_text(report_json)
    print(report_json, flush=True)

    return run(args, upsample=errors, up_weight=jtt_args.up_weight)


if __name__ == "__main__":
    main()
