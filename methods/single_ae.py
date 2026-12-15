import numpy as np

from evaluation import finalize
from models import SingleAE
from scoring import single_ae_errors
from training import SingleAETrainer
from utils import set_seed
from .base import Method


class SingleAEMethod(Method):
    name = "single_ae"

    def run(self, data, frame_hw=None, want_speed=False):
        cfg = self.cfg
        print("\n  --- single_ae ---")
        trainer = SingleAETrainer(cfg)
        per_seed, times = [], []
        for seed in cfg.seeds:
            set_seed(seed)
            model = SingleAE(data.in_dim, cfg.hidden_dim, cfg.latent_dim).to(cfg.device)
            model, t = trainer.fit(model, data.train_w, seed)
            times.append(t)
            win = {n: single_ae_errors(model, w, cfg.device) for n, (w, _) in data.test_w.items()}
            m = self.evaluate_windows(win, data)
            per_seed.append(m)
            print(f"      seed {seed}: AUC={m['auc']:.4f} macro={m['macro_auc']:.4f}")
            del model
        res = finalize(per_seed)
        res["train_time_mean_s"] = float(np.mean(times))
        return res
