import random
import re

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def natural_sort_key(p):
    s = p.stem if hasattr(p, "stem") else str(p)
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", s)]


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
