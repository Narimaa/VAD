from evaluation import finalize
from scoring import knn_scores
from .base import Method


class KNNMethod(Method):
    name = "knn"

    def run(self, data, frame_hw=None, want_speed=False):
        cfg = self.cfg
        print(f"\n  --- knn (k={cfg.knn_k}, deterministic) ---")
        tr = data.train_w.to(cfg.device)
        win = {n: knn_scores(tr, w, cfg.knn_k, cfg.device) for n, (w, _) in data.test_w.items()}
        m = self.evaluate_windows(win, data)
        print(f"      AUC={m['auc']:.4f} macro={m['macro_auc']:.4f}")
        return finalize([m])
