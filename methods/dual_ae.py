import numpy as np
import torch
from sklearn.metrics import roc_curve

from benchmark import measure_speed
from evaluation import finalize
from models import DualDecoderAE
from scoring import dual_ae_errors
from training import DualAETrainer
from utils import count_params, set_seed
from .base import Method


class DualAEMethod(Method):
    """Proposed detector. mode = "adversarial" or "plain"."""

    def __init__(self, cfg, mode):
        super().__init__(cfg)
        self.name = mode
        self.mode = mode

    def run(self, data, frame_hw=None, want_speed=False):
        cfg = self.cfg
        in_dim = data.in_dim
        print(f"\n  --- {self.mode} ---")
        trainer = DualAETrainer(cfg, self.mode)
        per_seed, curves, hists, times = [], [], [], []
        speed, n_params = None, None
        for si, seed in enumerate(cfg.seeds):
            set_seed(seed)
            model = DualDecoderAE(in_dim, cfg.hidden_dim, cfg.latent_dim).to(cfg.device)
            n_params = count_params(model)
            model, hist = trainer.fit(model, data.train_w, seed)
            times.append(hist["train_time_s"])
            hists.append(hist)
            win = {}
            for n, (w, _) in data.test_w.items():
                e1, e2 = dual_ae_errors(model, w, cfg.device)
                win[n] = cfg.alpha * e1 + cfg.beta * e2
            m, (s, l) = self.evaluate_windows(win, data, return_pooled=True)
            per_seed.append(m)
            fpr, tpr, _ = roc_curve(l, s)
            curves.append((fpr, tpr))
            print(f"      seed {seed}: AUC={m['auc']:.4f} macro={m['macro_auc']:.4f} "
                  f"PR-AUC={m['pr_auc']:.4f} EER={m['eer']:.4f} ({times[-1]:.1f}s)")
            if si == 0 and want_speed:
                speed = measure_speed(model, cfg, frame_hw, in_dim)
            del model
            if cfg.device == "cuda":
                torch.cuda.empty_cache()
        res = finalize(per_seed)
        res.update({"params": n_params, "train_time_s": times,
                    "train_time_mean_s": float(np.mean(times)),
                    "train_time_std_s": float(np.std(times)),
                    "history": hists, "curves": curves,
                    "minibatches_per_epoch": data.train_w.size(0) // cfg.batch_size})
        if speed:
            res["speed"] = speed
        return res
