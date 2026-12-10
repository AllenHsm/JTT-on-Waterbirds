import numpy as np

N_GROUPS = 4
GROUP_NAMES = ["landbird_land", "landbird_water", "waterbird_land", "waterbird_water"]


def group_metrics(
    preds: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    train_group_counts: np.ndarray,
) -> dict:
    is_correct = np.asarray(preds) == np.asarray(labels)
    groups = np.asarray(groups, dtype=int)

    counts = np.bincount(groups, minlength=N_GROUPS)
    correct_counts = np.bincount(groups, weights=is_correct, minlength=N_GROUPS)

    present = counts > 0
    group_acc = np.full(N_GROUPS, np.nan, dtype=float)
    group_acc[present] = correct_counts[present] / counts[present]

    weights = np.asarray(train_group_counts, dtype=float)[present]
    weights /= weights.sum()

    return {
        "mean_acc": float(is_correct.mean()),
        "weighted_acc": float(group_acc[present] @ weights),
        "worst_group_acc": float(group_acc[present].min()),
        "group_acc": dict(zip(GROUP_NAMES, group_acc.tolist())),
        "group_count": dict(zip(GROUP_NAMES, counts.tolist())),
    }
