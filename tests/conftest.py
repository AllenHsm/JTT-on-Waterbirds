import pandas as pd
import pytest
from PIL import Image


@pytest.fixture
def tiny_root(tmp_path):
    """Eight images per split, two per group, in the release's metadata format."""
    rows = []
    for split in range(3):
        for i in range(8):
            y, place = (i // 2) // 2, (i // 2) % 2
            name = f"c{y}/img_{split}_{i}.jpg"
            (tmp_path / f"c{y}").mkdir(exist_ok=True)
            Image.new("RGB", (40 + i, 30), color=(30 * i, 100 * y, 100 * place)).save(tmp_path / name)
            rows.append(dict(img_id=len(rows), img_filename=name, y=y, split=split,
                             place=place, place_filename="x"))
    pd.DataFrame(rows).to_csv(tmp_path / "metadata.csv", index=False)
    return tmp_path
