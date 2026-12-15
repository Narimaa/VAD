import argparse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import torch

DESCRIPTION = """Video anomaly detection with a dual-decoder autoencoder on frozen
ResNet-18 appearance + motion features (UCSD Ped2, CUHK Avenue)."""


@dataclass
class Config:
    dataset: str = "ped2"
    root: Optional[str] = None
    cache_dir: Path = Path("cache")
    out_dir: Path = Path("results")
    # features
    img_size: int = 224
    patch_scales: Tuple[int, ...] = (7, 4, 2)
    pca_dim: int = 256
    pca_max_fit_frames: int = 0
    random_backbone: bool = False
    # windows
    window: int = 16
    stride: int = 2
    # model / training
    latent_dim: int = 128
    hidden_dim: int = 1024
    batch_size: int = 64
    lr: float = 1e-4
    epochs: int = 100
    grad_clip: float = 1.0
    warmup_epochs: int = 5
    # scoring
    alpha: float = 0.5
    beta: float = 0.5
    frame_agg: str = "max"
    tail_fill: bool = True
    # experiment
    seeds: List[int] = field(default_factory=lambda: [42, 777, 123, 2026, 0])
    feature_modes: List[str] = field(default_factory=lambda: ["appearance", "motion", "fused"])
    methods: List[str] = field(default_factory=lambda: ["adversarial", "plain", "single_ae", "pca_recon", "knn"])
    knn_k: int = 5
    pca_recon_k: int = 128
    measure_speed: bool = True
    make_figures: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def stream_dim(self):
        """Feature size of one stream (35,328 with scales 7, 4, 2)."""
        return 512 * sum(s * s for s in self.patch_scales)

    def to_dict(self):
        d = asdict(self)
        d["stream_dim"] = self.stream_dim
        return d

    @classmethod
    def from_args(cls, args):
        csv = lambda s: [x.strip() for x in s.split(",") if x.strip()]
        return cls(
            dataset=args.dataset, root=args.root,
            cache_dir=Path(args.cache_dir or f"cache_{args.dataset}"),
            out_dir=Path(args.out_dir or f"results_{args.dataset}"),
            pca_dim=args.pca_dim, pca_max_fit_frames=args.pca_max_fit_frames,
            random_backbone=args.random_backbone,
            window=args.window, stride=args.stride, epochs=args.epochs,
            frame_agg=args.frame_agg, tail_fill=not args.no_tail_fill,
            seeds=[int(s) for s in csv(args.seeds)],
            feature_modes=csv(args.features), methods=csv(args.methods),
            knn_k=args.knn_k, pca_recon_k=args.pca_recon_k,
            measure_speed=not args.no_fps, make_figures=not args.no_figures)


def build_parser():
    ap = argparse.ArgumentParser(description=DESCRIPTION)
    ap.add_argument("--dataset", choices=["ped2", "avenue"], default="ped2")
    ap.add_argument("--root", default=None)
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--features", default="appearance,motion,fused")
    ap.add_argument("--methods", default="adversarial,plain,single_ae,pca_recon,knn")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seeds", default="42,777,123,2026,0")
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--pca_dim", type=int, default=256)
    ap.add_argument("--pca_max_fit_frames", type=int, default=0,
                    help="0 = use all training frames (lower it if RAM is short)")
    ap.add_argument("--frame_agg", choices=["max", "mean"], default="max")
    ap.add_argument("--no_tail_fill", action="store_true",
                    help="leave frames not covered by any window as NaN (dropped in metrics)")
    ap.add_argument("--knn_k", type=int, default=5)
    ap.add_argument("--pca_recon_k", type=int, default=128)
    ap.add_argument("--no_fps", action="store_true")
    ap.add_argument("--no_figures", action="store_true")
    ap.add_argument("--random_backbone", action="store_true",
                    help="smoke tests only (random ResNet weights)")
    return ap


def parse_config(argv=None):
    return build_parser().parse_args(argv)
