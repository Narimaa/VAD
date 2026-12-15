import re

import numpy as np

from ..utils import natural_sort_key
from .base import VideoDataset


class CUHKAvenue(VideoDataset):
    """Official release: training_vol/volXX.mat, testing_vol/volXX.mat (variable 'vol')
    and testing_label_mask/{i}_label.mat (variable 'volLabel', 1 x N cell of masks).
    The label folder may sit under ground_truth_demo/."""
    name = "avenue"
    default_root = "Datasets/Avenue"

    def __init__(self, root=None):
        super().__init__(root)
        self.dirs = {"Train": self.root / "training_vol",
                     "Test": self.root / "testing_vol"}

    def list_names(self, split):
        return [p.stem for p in sorted(self.dirs[split].glob("vol*.mat"),
                                       key=natural_sort_key)]

    def load_frames(self, split, name):
        from scipy.io import loadmat
        mat = loadmat(str(self.dirs[split] / f"{name}.mat"))
        vol = mat.get("vol")
        if vol is None:  # fall back to the first 3-D array in the file
            vol = next(v for k, v in mat.items()
                       if not k.startswith("_") and hasattr(v, "ndim") and v.ndim == 3)
        vol = np.asarray(vol)
        if vol.ndim != 3:
            raise ValueError(f"Unexpected volume shape {vol.shape} in {name}")
        vol = np.moveaxis(vol, int(np.argmax(vol.shape)), 0)  # frame axis first
        if vol.dtype != np.uint8:
            if vol.max() <= 1.0:
                vol = vol * 255.0
            vol = np.clip(vol, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(vol)

    def _label_dir(self):
        for c in (self.root / "testing_label_mask",
                  self.root / "ground_truth_demo" / "testing_label_mask"):
            if c.is_dir():
                return c
        raise FileNotFoundError("testing_label_mask folder not found under " + str(self.root))

    def load_labels(self, name):
        from scipy.io import loadmat
        idx = int(re.findall(r"\d+", name)[0])
        mat = loadmat(str(self._label_dir() / f"{idx}_label.mat"))
        cells = mat.get("volLabel")
        if cells is None:
            cells = next(v for k, v in mat.items()
                         if not k.startswith("_") and isinstance(v, np.ndarray))
        out = []
        for c in np.asarray(cells).reshape(-1):
            if hasattr(c, "toarray"):  # sparse mask
                c = c.toarray()
            out.append(int(np.any(np.asarray(c) > 0)))
        return np.array(out, dtype=np.int64)

    def cache_key(self, split, name):
        return f"avenue_{split}_{name}"
