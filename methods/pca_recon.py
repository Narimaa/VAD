from sklearn.decomposition import PCA

from evaluation import finalize
from scoring import pca_recon_error
from .base import Method


class PCAReconMethod(Method):
    name = "pca_recon"

    def run(self, data, frame_hw=None, want_speed=False):
        cfg = self.cfg
        print(f"\n  --- pca_recon (k={cfg.pca_recon_k}) ---")
        Xtr = data.train_w.numpy()
        k = min(cfg.pca_recon_k, Xtr.shape[0] - 1, Xtr.shape[1])
        per_seed = []
        for seed in cfg.seeds:
            pca = PCA(n_components=k, svd_solver="randomized", random_state=seed).fit(Xtr)
            win = {n: pca_recon_error(pca, w.numpy()) for n, (w, _) in data.test_w.items()}
            m = self.evaluate_windows(win, data)
            per_seed.append(m)
            print(f"      seed {seed}: AUC={m['auc']:.4f} macro={m['macro_auc']:.4f}")
        return finalize(per_seed)
