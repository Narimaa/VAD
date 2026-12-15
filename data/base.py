from abc import ABC, abstractmethod
from pathlib import Path


class VideoDataset(ABC):
    """Interface of a dataset: list_names(split), load_frames(split, name) -> (N,H,W) uint8,
    load_labels(name) -> (N,) frame-level labels (1 = anomalous), cache_key(split, name)."""
    name = ""
    default_root = ""

    def __init__(self, root=None):
        self.root = Path(root or self.default_root)

    @abstractmethod
    def list_names(self, split): ...

    @abstractmethod
    def load_frames(self, split, name): ...

    @abstractmethod
    def load_labels(self, name): ...

    @abstractmethod
    def cache_key(self, split, name): ...
