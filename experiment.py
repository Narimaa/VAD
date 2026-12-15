import numpy as np
import torch
from tqdm import tqdm

from data import get_dataset
from features import FeatureExtractor, build_window_data, slice_features
from methods import build_method
from reporting import (plot_loss_curves, plot_roc, print_summary, save_metrics)
from reporting.summary import reference_features


class Experiment:
    """Orchestrates the whole study: feature extraction (cached), then for every feature
    configuration (appearance / motion / fused) every method, then reports and figures."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.ds = get_dataset(cfg.dataset, cfg.root)
        self.train_full = self.test_full = self.gt = None
        self.frame_hw = None

    # ---- [1] features and labels
    def load_features(self):
        cfg, ds = self.cfg, self.ds
        extractor = FeatureExtractor(cfg)
        train_names, test_names = ds.list_names("Train"), ds.list_names("Test")
        self.train_full = {n: extractor.get_sequence_features(ds, "Train", n)
                           for n in tqdm(train_names, desc="Train")}
        self.test_full = {n: extractor.get_sequence_features(ds, "Test", n)
                          for n in tqdm(test_names, desc="Test")}
        del extractor
        self.gt = {n: ds.load_labels(n) for n in test_names}
        for n in test_names:
            if len(self.gt[n]) != self.test_full[n].size(0):
                print(f"  [warn] {n}: {len(self.gt[n])} labels vs "
                      f"{self.test_full[n].size(0)} frames (truncated to the shorter)")
        self.frame_hw = ds.load_frames("Test", test_names[0]).shape[1:3]
        rates = [100 * float(np.mean(g)) for g in self.gt.values()]
        print(f"  Train videos: {len(self.train_full)} | test videos: {len(self.test_full)} | "
              f"anomaly rate per video: min={min(rates):.1f}% max={max(rates):.1f}%")

    # ---- [2] one feature configuration
    def run_feature_mode(self, feat_mode):
        cfg = self.cfg
        print(f"\n{'#' * 78}\n# FEATURES: {feat_mode}\n{'#' * 78}")
        tr = {n: slice_features(f, feat_mode, cfg.stream_dim) for n, f in self.train_full.items()}
        te = {n: slice_features(f, feat_mode, cfg.stream_dim) for n, f in self.test_full.items()}
        data = build_window_data(tr, te, self.gt, cfg)  # PCA + Min-Max refitted per configuration
        print(f"    Train windows: {tuple(data.train_w.shape)} | test videos: {len(data.test_w)}")

        res = {}
        speed_here = cfg.measure_speed and feat_mode == "fused"
        for name in cfg.methods:
            method = build_method(name, cfg)
            res[name] = method.run(data, self.frame_hw,
                                   want_speed=speed_here and name == "adversarial")
        res["_info"] = {"pca_explained_variance": data.pipeline.explained,
                        "in_dim": data.in_dim, "n_train_windows": int(data.train_w.size(0))}
        return res

    # ---- full run
    def run(self):
        cfg = self.cfg
        fig_dir = cfg.out_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)

        print("=" * 78)
        print(f"Dual-decoder AE VAD | dataset={cfg.dataset} | device={cfg.device}")
        if cfg.device == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Seeds {cfg.seeds} | T={cfg.window} S={cfg.stride} | epochs={cfg.epochs} "
              f"| frame aggregation={cfg.frame_agg}")
        print(f"Features {cfg.feature_modes} | methods {cfg.methods}")
        print("=" * 78)

        self.load_features()
        results = {feat: self.run_feature_mode(feat) for feat in cfg.feature_modes}

        print_summary(results, self.gt, cfg)
        ref = reference_features(results, cfg)
        if cfg.make_figures and ("adversarial" in results[ref] or "plain" in results[ref]):
            print(f"\n{'=' * 78}\nFigures ({ref} features)\n{'=' * 78}")
            plot_loss_curves(results[ref], fig_dir)
            plot_roc(results[ref], fig_dir)
        save_metrics(results, cfg)
        return results
