from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from wbjtt.metrics import N_GROUPS


SPLITS = {"train": 0, "val": 1, "test": 2}
IMAGE_SIZE = 224
_RESIZE = int(IMAGE_SIZE * 256 / 224)
_MEAN, _STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

TRANSFORM = transforms.Compose([
    transforms.Resize((_RESIZE, _RESIZE)),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])


def load_metadata(root: Path) -> pd.DataFrame:
    meta = pd.read_csv(Path(root) / "metadata.csv")
    
    # 2 * bird type + background
    meta["group"] = 2 * meta["y"] + meta["place"]
    return meta

def train_group_counts(meta: pd.DataFrame) -> np.ndarray:
    train = meta[meta["split"] == SPLITS["train"]]
    return np.bincount(train["group"], minlength=N_GROUPS)


class Waterbirds(Dataset):
    """One split of Waterbirds
    """

    def __init__(self, root: Path, meta: pd.DataFrame, split: str,
                labels: np.ndarray | None = None):
        self.root = Path(root)
        self.meta = meta[meta["split"] == SPLITS[split]].reset_index(drop=True)
        self.labels = self.meta["y"].to_numpy() if labels is None else np.asarray(labels)
        assert len(self.labels) == len(self.meta)
        self.groups = self.meta["group"].to_numpy()

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, i: int):
        '''return (image, label, group, index)'''
        with Image.open(self.root / self.meta.at[i, "img_filename"]) as img:
            image = TRANSFORM(img.convert("RGB"))
        return image, int(self.labels[i]), int(self.groups[i]), i