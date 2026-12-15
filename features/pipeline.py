from dataclasses import dataclass

import numpy as np
import torch
from sklearn.decomposition import PCA


def slice_features(f, feat_mode, stream_dim):
    if feat_mode == "appearance":
        return f[:, :stream_dim]
    if feat_mode == "motion":
        return f[:, stream_dim:]
    return f  # fused


class FeaturePipeline:
    """PCA + per-dimension Min-Max, fitted on the training split only."""

    def __init__(self, pca_dim, max_fit_frames=0):
        self.pca_dim, self.max_fit_frames = pca_dim, max_fit_frames
        self.pca = self.min_val = self.range = self.explained = None

    def fit(self, feats_list):
        X = np.concatenate([f.numpy() for f in feats_list], axis=0)
        if self.max_fit_frames and X.shape[0] > self.max_fit_frames:
            rng = np.random.RandomState(0)
            X = X[rng.choice(X.shape[0], self.max_fit_frames, replace=False)]
        k = min(self.pca_dim, X.shape[0], X.shape[1]) if self.pca_dim else 0
        print(f"    PCA fit on {X.shape[0]} frames, {X.shape[1]} dims -> {k}")
        if k and k < X.shape[1]:
            self.pca = PCA(n_components=k, svd_solver="randomized",
                           random_state=0).fit(X)
            X = self.pca.transform(X)
            self.explained = float(self.pca.explained_variance_ratio_.sum())
            print(f"    PCA: {100 * self.explained:.1f}% explained variance")
        self.min_val = torch.from_numpy(X.min(0).astype(np.float32))
        self.range = (torch.from_numpy(X.max(0).astype(np.float32))
                      - self.min_val).clamp_min(1e-6)
        return self

    def transform(self, x):
        if self.pca is not None:
            x = torch.from_numpy(self.pca.transform(x.cpu().numpy()).astype(np.float32))
        return ((x - self.min_val) / self.range).clamp(0.0, 1.0)


def make_windows(feats, window, stride):
    """Sliding windows of `window` frames, flattened to (n_windows, window*d)."""
    starts = torch.arange(0, feats.size(0) - window + 1, stride)
    wins = torch.stack([feats[s:s + window] for s in starts], 0)
    return wins.reshape(wins.size(0), -1), starts


@dataclass
class WindowData:
    """Windowed features of one feature configuration.
    test_w[name] = (windows, start indices); n_frames[name]; gt[name] = frame labels."""
    train_w: torch.Tensor
    test_w: dict
    n_frames: dict
    gt: dict
    pipeline: FeaturePipeline

    @property
    def in_dim(self):
        return self.train_w.size(1)


def build_window_data(train_feats, test_feats, gt, cfg):
    """Fit the pipeline on train features, then window train and test videos."""
    pipe = FeaturePipeline(cfg.pca_dim, cfg.pca_max_fit_frames)
    pipe.fit(list(train_feats.values()))
    train_w = torch.cat([make_windows(pipe.transform(f), cfg.window, cfg.stride)[0]
                         for f in train_feats.values() if f.size(0) >= cfg.window], 0)
    test_w, n_frames, gt_ok = {}, {}, {}
    for n, f in test_feats.items():
        if f.size(0) < cfg.window:
            print(f"    [skip] {n}: {f.size(0)} frames < window {cfg.window}")
            continue
        wins, starts = make_windows(pipe.transform(f), cfg.window, cfg.stride)
        test_w[n], n_frames[n], gt_ok[n] = (wins, starts.numpy()), f.size(0), gt[n]
    return WindowData(train_w, test_w, n_frames, gt_ok, pipe)
