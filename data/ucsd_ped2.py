import numpy as np
from PIL import Image

from ..utils import natural_sort_key
from .base import VideoDataset


class UCSDPed2(VideoDataset):
    name = "ped2"
    default_root = "Datasets/UCSDped2"

    def list_names(self, split):
        d = self.root / split
        names = sorted(x.name for x in d.iterdir()
                       if x.is_dir() and not x.name.endswith("_gt")
                       and not x.name.startswith("."))
        if split == "Test":  # keep only videos with ground truth
            names = [n for n in names if (d / f"{n}_gt").exists()]
        return names

    def load_frames(self, split, name):
        d = self.root / split / name
        files = sorted(list(d.glob("*.tif")) + list(d.glob("*.tiff")),
                       key=natural_sort_key)
        return np.stack([np.array(Image.open(p).convert("L")) for p in files])

    def load_labels(self, name):
        files = sorted((self.root / "Test" / f"{name}_gt").glob("*.bmp"),
                       key=natural_sort_key)
        return np.array([int(np.asarray(Image.open(f).convert("L")).max() > 0)
                         for f in files], dtype=np.int64)

    def cache_key(self, split, name):
        return f"{split}_{name}"
