import time

import numpy as np
import torch

from features import build_resnet18, compute_flow_hsv
from utils import sync


def measure_speed(model, cfg, frame_hw, in_dim, n_warmup=10, n_iter=50):
    """Components are timed separately at batch size one (two ResNet-18 passes, Farneback
    on random-noise frames at native resolution, detector per window); decoding, resizing,
    pooling and PCA projection are excluded, so the FPS values are indicative."""
    dev = cfg.device
    model.eval()
    resnet = build_resnet18(dev, pretrained=False)
    w = torch.rand(1, in_dim, device=dev)
    x = torch.randn(1, 3, cfg.img_size, cfg.img_size, device=dev)
    g1 = np.random.randint(0, 255, tuple(frame_hw), dtype=np.uint8)
    g2 = np.random.randint(0, 255, tuple(frame_hw), dtype=np.uint8)

    def timeit(fn, n=n_iter, warm=n_warmup):
        for _ in range(warm):
            fn()
        sync(dev)
        t0 = time.time()
        for _ in range(n):
            fn()
        sync(dev)
        return (time.time() - t0) / n

    def detector():
        with torch.no_grad():
            w1 = model.D1(model.E(w))
            model.D2(model.E(w1))

    def backbone():
        with torch.no_grad():
            resnet(x)

    t_win = timeit(detector, 200)
    t_feat = timeit(backbone)
    t_flow = timeit(lambda: compute_flow_hsv(g1, g2), 20, 3)
    # one window is scored every `stride` frames -> detector cost per frame = t_win / stride
    t_frame = 2 * t_feat + t_flow + t_win / cfg.stride
    # conservative variant: charge every frame with all T/S windows covering it
    t_frame_cons = 2 * t_feat + t_flow + t_win * cfg.window / cfg.stride
    return {"windows_per_s": 1 / t_win, "t_window_ms": 1e3 * t_win,
            "t_resnet_ms": 1e3 * t_feat, "t_flow_ms": 1e3 * t_flow,
            "t_frame_ms": 1e3 * t_frame, "fps_e2e": 1 / t_frame,
            "fps_e2e_conservative": 1 / t_frame_cons,
            "feature_share": (2 * t_feat + t_flow) / t_frame,
            "resnet_params": sum(p.numel() for p in resnet.parameters())}
