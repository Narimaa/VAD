import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from utils import sync
from .schedule import get_lr


def make_loader(windows, cfg, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(TensorDataset(windows), batch_size=cfg.batch_size, shuffle=True,
                      drop_last=True, generator=g, num_workers=0)


class DualAETrainer:
    """Two-phase training. mode = "adversarial" (scheduled losses, weights 1/n and
    1-1/n with n the epoch index) or "plain" (weights 1 and 0: pure reconstruction).
    Phase 1 updates {E, D1}; phase 2 recomputes the passes with the updated E, D1
    and updates {E, D2}. In plain mode the adversarial passes have weight 0 and
    are skipped (identical gradients, cheaper)."""

    def __init__(self, cfg, mode):
        assert mode in ("adversarial", "plain")
        self.cfg, self.mode = cfg, mode

    def fit(self, model, windows, seed, verbose=True):
        cfg, mode = self.cfg, self.mode
        adv = mode == "adversarial"
        model.to(cfg.device).train()
        params1 = list(model.E.parameters()) + list(model.D1.parameters())
        params2 = list(model.E.parameters()) + list(model.D2.parameters())
        opt1 = torch.optim.Adam(params1, lr=cfg.lr)
        opt2 = torch.optim.Adam(params2, lr=cfg.lr)
        dl = make_loader(windows, cfg, seed)
        history = {"L_AE1": [], "L_AE2": []}

        sync(cfg.device)
        t0 = time.time()
        for epoch in range(1, cfg.epochs + 1):
            lr = get_lr(epoch - 1, cfg)
            for opt in (opt1, opt2):
                for pg in opt.param_groups:
                    pg["lr"] = lr
            n = epoch
            l1s, l2s = [], []
            for (w,) in dl:
                w = w.to(cfg.device)
                # --- phase 1: AE1 (fool AE2) -> update E, D1
                w1 = model.D1(model.E(w))
                if adv:
                    w2_on_w1 = model.D2(model.E(w1))
                    L1 = (1 / n) * F.mse_loss(w1, w) + (1 - 1 / n) * F.mse_loss(w2_on_w1, w)
                else:
                    L1 = F.mse_loss(w1, w)
                opt1.zero_grad()
                L1.backward()
                torch.nn.utils.clip_grad_norm_(params1, cfg.grad_clip)
                opt1.step()
                # --- phase 2: AE2 (tell real from AE1 outputs) -> update E, D2
                z = model.E(w)
                w2 = model.D2(z)
                if adv:
                    w2_on_w1 = model.D2(model.E(model.D1(z)))
                    L2 = (1 / n) * F.mse_loss(w2, w) - (1 - 1 / n) * F.mse_loss(w2_on_w1, w)
                else:
                    L2 = F.mse_loss(w2, w)
                opt2.zero_grad()
                L2.backward()
                torch.nn.utils.clip_grad_norm_(params2, cfg.grad_clip)
                opt2.step()
                l1s.append(L1.item())
                l2s.append(L2.item())
            history["L_AE1"].append(float(np.mean(l1s)))
            history["L_AE2"].append(float(np.mean(l2s)))
            if verbose and (epoch % 25 == 0 or epoch == 1 or epoch == cfg.epochs):
                print(f"      [{mode} s{seed} ep{epoch:3d} lr={lr:.2e}] "
                      f"L1={np.mean(l1s):.4f} L2={np.mean(l2s):.4f}")
        sync(cfg.device)
        history["train_time_s"] = time.time() - t0
        return model, history


class SingleAETrainer:
    def __init__(self, cfg):
        self.cfg = cfg

    def fit(self, model, windows, seed, verbose=True):
        cfg = self.cfg
        model.to(cfg.device).train()
        params = list(model.E.parameters()) + list(model.D.parameters())
        opt = torch.optim.Adam(params, lr=cfg.lr)
        dl = make_loader(windows, cfg, seed)
        sync(cfg.device)
        t0 = time.time()
        for epoch in range(1, cfg.epochs + 1):
            lr = get_lr(epoch - 1, cfg)
            for pg in opt.param_groups:
                pg["lr"] = lr
            ls = []
            for (w,) in dl:
                w = w.to(cfg.device)
                loss = F.mse_loss(model.D(model.E(w)), w)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                opt.step()
                ls.append(loss.item())
            if verbose and (epoch % 25 == 0 or epoch == 1 or epoch == cfg.epochs):
                print(f"      [single_ae s{seed} ep{epoch:3d}] L={np.mean(ls):.4f}")
        sync(cfg.device)
        return model, time.time() - t0
