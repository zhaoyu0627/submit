from __future__ import annotations

from pathlib import Path
from typing import Callable, Literal

import scipy.io as sio
from PIL import Image
from torch.utils.data import Dataset


Split = Literal["train", "val", "test", "trainval"]


class Flowers102Dataset(Dataset):
    """Oxford 102 Category Flower Dataset using the official MATLAB splits."""

    split_keys = {
        "train": ("trnid",),
        "val": ("valid",),
        "test": ("tstid",),
        "trainval": ("trnid", "valid"),
    }

    def __init__(
        self,
        root: str | Path = "data/flowers102",
        split: Split = "train",
        transform: Callable | None = None,
    ) -> None:
        self.root = Path(root)
        self.image_dir = self.root / "jpg"
        self.split = split
        self.transform = transform

        if split not in self.split_keys:
            raise ValueError(f"Unknown split {split!r}; expected one of {sorted(self.split_keys)}")

        label_path = self.root / "imagelabels.mat"
        split_path = self.root / "setid.mat"
        if not label_path.exists() or not split_path.exists() or not self.image_dir.exists():
            raise FileNotFoundError(
                "Expected data root to contain jpg/, imagelabels.mat, and setid.mat. "
                f"Got: {self.root.resolve()}"
            )

        labels = sio.loadmat(label_path)["labels"].reshape(-1)
        split_data = sio.loadmat(split_path)

        image_ids: list[int] = []
        for key in self.split_keys[split]:
            image_ids.extend(int(i) for i in split_data[key].reshape(-1))

        self.samples: list[tuple[Path, int]] = []
        for image_id in image_ids:
            image_path = self.image_dir / f"image_{image_id:05d}.jpg"
            target = int(labels[image_id - 1]) - 1
            self.samples.append((image_path, target))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, target = self.samples[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, target


def describe_dataset(root: str | Path = "data/flowers102") -> dict[str, int]:
    """Return split sizes for quick sanity checks."""

    return {
        split: len(Flowers102Dataset(root=root, split=split))
        for split in ("train", "val", "test")
    }
