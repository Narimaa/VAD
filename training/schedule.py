import numpy as np


def get_lr(epoch, cfg):
    """Linear warm-up followed by cosine decay to 0.01 * base LR (epoch is 0-based)."""
    if epoch < cfg.warmup_epochs:
        return cfg.lr * (epoch + 1) / cfg.warmup_epochs
    p = (epoch - cfg.warmup_epochs) / max(1, cfg.epochs - cfg.warmup_epochs)
    return cfg.lr * (0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * p)))
