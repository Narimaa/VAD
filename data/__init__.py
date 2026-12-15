from .avenue import CUHKAvenue
from .base import VideoDataset
from .ucsd_ped2 import UCSDPed2

DATASETS = {"ped2": UCSDPed2, "avenue": CUHKAvenue}


def get_dataset(name, root=None):
    return DATASETS[name](root)


__all__ = ["VideoDataset", "UCSDPed2", "CUHKAvenue", "DATASETS", "get_dataset"]
