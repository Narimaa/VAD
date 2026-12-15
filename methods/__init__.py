from .base import Method
from .dual_ae import DualAEMethod
from .knn import KNNMethod
from .pca_recon import PCAReconMethod
from .single_ae import SingleAEMethod

METHODS = {
    "adversarial": lambda cfg: DualAEMethod(cfg, "adversarial"),
    "plain": lambda cfg: DualAEMethod(cfg, "plain"),
    "single_ae": SingleAEMethod,
    "pca_recon": PCAReconMethod,
    "knn": KNNMethod,
}


def build_method(name, cfg):
    if name not in METHODS:
        raise ValueError(f"Unknown method '{name}'. Available: {sorted(METHODS)}")
    return METHODS[name](cfg)


__all__ = ["Method", "DualAEMethod", "SingleAEMethod", "PCAReconMethod", "KNNMethod",
           "METHODS", "build_method"]
