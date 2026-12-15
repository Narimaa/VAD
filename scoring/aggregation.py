import numpy as np


def aggregate_to_frames(w_scores, starts, n_frames, window, mode="max", fill_tail=True):
    """Frame score from the windows covering the frame (max or mean). Trailing frames
    not covered by any window inherit the score of the last covered frame."""
    w = np.asarray(w_scores, dtype=np.float64)
    st = np.asarray(starts)
    if mode == "max":
        fs = np.full(n_frames, -np.inf)
        for k in range(window):
            idx = st + k
            fs[idx] = np.maximum(fs[idx], w)
        fs[np.isinf(fs)] = np.nan
    else:
        acc, cnt = np.zeros(n_frames), np.zeros(n_frames)
        for k in range(window):
            idx = st + k
            acc[idx] += w
            cnt[idx] += 1
        fs = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    if fill_tail:
        valid = np.flatnonzero(~np.isnan(fs))
        if len(valid):
            fs[valid[-1] + 1:] = fs[valid[-1]]
    return fs


def windows_to_frames(win_scores, data, cfg):
    """win_scores[name] -> frame scores, using the window starts stored in `data`."""
    return {n: aggregate_to_frames(win_scores[n], data.test_w[n][1], data.n_frames[n],
                                   cfg.window, cfg.frame_agg, cfg.tail_fill)
            for n in win_scores}
