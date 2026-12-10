import numpy as np

_MAX_RATE = 0.5


def flip_labels(labels: np.ndarray, rate: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Flip exactly round(rate * n) binary labels chosen uniformly at random.
    """
    labels = np.asarray(labels)
    if not 0 <= rate < _MAX_RATE:
        raise ValueError(f"noise rate must be in [0, {_MAX_RATE}), got {rate}")
    
    n_flip = int(round(rate * len(labels)))
    rng = np.random.default_rng(seed)
    is_flipped = np.zeros(len(labels), dtype=bool)
    is_flipped[rng.choice(len(labels), size=n_flip, replace=False)] = True
    noisy = np.where(is_flipped, 1 - labels, labels)
    return noisy, is_flipped
