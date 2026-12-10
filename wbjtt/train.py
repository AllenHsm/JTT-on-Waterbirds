"""
Defaults reproduce the authors' Waterbirds ERM command from the JTT README
(SGD momentum 0.9, lr 1e-5, weight decay 1.0, batch 64, 300 epochs).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision.models import ResNet50_Weights, resnet50

from wbjtt.data import SPLITS, Waterbirds, load_metadata, train_group_counts
from wbjtt.metrics import group_metrics
from wbjtt.noise import flip_labels


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="directory containing metadata.csv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--noise-rate", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise-seed", type=int, help="defaults to --seed")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default=None, help="cuda, mps or cpu; auto by default")
    parser.add_argument("--max-batches", type=int,
                        help="cap batches per epoch and per eval split, for timing pilots")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="random init; for tests and timing without downloading weights")
    parser.add_argument("--resume", action="store_true", help="continue from OUT/last.pt")
    parser.add_argument("--save-epochs", type=int, nargs="*", default=[],
                        help="also save OUT/epoch{E}.pt after these (0-based) epochs, "
                            "e.g. as JTT identification models")

    args = parser.parse_args(argv)
    if args.noise_seed is None:
        args.noise_seed = args.seed
    return args


def pick_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(is_pretrained: bool) -> torch.nn.Module:
    # V1 weights are what the authors' torchvision-era code loaded.
    weights = ResNet50_Weights.IMAGENET1K_V1 if is_pretrained else None
    model = resnet50(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    return model


def train_epoch(model, loader, optimizer, device, max_batches=None) -> dict:
    model.train()
    total_loss = 0.0
    n_correct = 0
    n_seen = 0

    for step, (x, y, _, _) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break

        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)
        n_correct += (logits.argmax(1) == y).sum().item()
        n_seen += len(y)

    return {
        "loss": total_loss / n_seen,
        "acc": n_correct / n_seen,
        "n": n_seen,
    }


@torch.no_grad()
def predict(model, loader, device, max_batches=None) -> tuple[np.ndarray, ...]:
    """Predictions, observed labels and groups for (a prefix of) a split."""
    model.eval()
    preds, labels, groups = [], [], []

    for step, (x, y, g, _) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break

        preds.append(model(x.to(device)).argmax(1).cpu())
        labels.append(y)
        groups.append(g)

    return tuple(torch.cat(t).numpy() for t in (preds, labels, groups))


def make_loader(dataset, args: argparse.Namespace, is_train: bool, generator=None) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=is_train,
        num_workers=args.num_workers,
        generator=generator,
        persistent_workers=args.num_workers > 0,
    )


def run(args: argparse.Namespace, upsample: np.ndarray | None = None,
        up_weight: int = 0) -> dict:
    """Train, select by validation worst-group accuracy, and test.

    `upsample` holds training indices to repeat `up_weight` extra times per
    epoch, which is how the authors' JTT implementation upweights its error set.
    """
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    # Prepare datasets and apply optional training-label noise.
    meta = load_metadata(args.data_root)
    counts = train_group_counts(meta)
    clean_labels = meta.loc[meta["split"] == SPLITS["train"], "y"].to_numpy()
    noisy_labels, is_flipped = flip_labels(clean_labels, args.noise_rate, args.noise_seed)
    np.savez(args.out / "train_labels.npz", noisy=noisy_labels, is_flipped=is_flipped)

    train_set = Waterbirds(args.data_root, meta, "train", labels=noisy_labels)
    if upsample is not None and up_weight > 0:
        extra_set = Subset(train_set, list(upsample) * up_weight)
        train_set = ConcatDataset([train_set, extra_set])

    val_set = Waterbirds(args.data_root, meta, "val")
    test_set = Waterbirds(args.data_root, meta, "test")

    loader_rng = torch.Generator().manual_seed(args.seed)
    train_loader = make_loader(train_set, args, is_train=True, generator=loader_rng)
    val_loader = make_loader(val_set, args, is_train=False)

    # Initialize model, optimizer, and optionally restore checkpoint state.
    model = build_model(not args.no_pretrained).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    start_epoch = 0
    best = {"worst_group_acc": -1.0, "epoch": -1}
    if args.resume:
        # Load to CPU first so `loader_rng` stays on CPU while `load_state_dict` moves weights.
        state = torch.load(args.out / "last.pt", map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = state["epoch"] + 1
        best = state["best"]
        train_loader.generator.set_state(state["loader_rng"])

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    with open(args.out / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # Main training and validation loop.
    for epoch in range(start_epoch, args.epochs):
        t0 = time.perf_counter()
        train_stats = train_epoch(model, train_loader, optimizer, device, args.max_batches)
        t1 = time.perf_counter()

        val_preds, val_labels, val_groups = predict(model, val_loader, device, args.max_batches)
        val_stats = group_metrics(val_preds, val_labels, val_groups, counts)
        t2 = time.perf_counter()

        record = {
            "epoch": epoch,
            "train": train_stats,
            "val": val_stats,
            "train_sec": t1 - t0,
            "val_sec": t2 - t1,
        }
        with open(args.out / "log.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")

        print(
            f"epoch {epoch} loss {train_stats['loss']:.4f} "
            f"train_acc {train_stats['acc']:.3f} "
            f"val_wga {val_stats['worst_group_acc']:.3f} "
            f"val_acc {val_stats['weighted_acc']:.3f} "
            f"({t1 - t0:.0f}s train, {t2 - t1:.0f}s val)",
            flush=True,
        )

        if val_stats["worst_group_acc"] > best["worst_group_acc"]:
            best = {"worst_group_acc": val_stats["worst_group_acc"], "epoch": epoch}
            torch.save(model.state_dict(), args.out / "best.pt")

        if epoch in args.save_epochs:
            torch.save(model.state_dict(), args.out / f"epoch{epoch}.pt")

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best": best,
            "loader_rng": train_loader.generator.get_state(),
        }
        torch.save(checkpoint, args.out / "last.pt")

    # Evaluate the best validation checkpoint on the test set.
    model.load_state_dict(torch.load(args.out / "best.pt", map_location=device))
    test_loader = make_loader(test_set, args, is_train=False)
    test_preds, test_labels, test_groups = predict(model, test_loader, device, args.max_batches)
    test_stats = group_metrics(test_preds, test_labels, test_groups, counts)

    summary = {
        "best_epoch": best["epoch"],
        "val_worst_group_acc": best["worst_group_acc"],
        "test": test_stats,
        "n_flipped": int(is_flipped.sum()),
    }
    with open(args.out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run(parse_args())