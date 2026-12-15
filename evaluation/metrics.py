import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

METRIC_KEYS = ["auc", "macro_auc", "pr_auc", "eer"]


def per_video_auc(s, l):
    ok = ~np.isnan(s)
    if ok.sum() >= 2 and len(np.unique(l[ok])) >= 2:
        return float(roc_auc_score(l[ok], s[ok]))
    return float("nan")  # undefined when a video has a single class


def compute_eer(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2)


def evaluate(frame_scores, gt, return_pooled=False):
    """Micro metrics on pooled frames + macro AUC (mean of per-video AUCs)."""
    all_s, all_l, per_seq = [], [], {}
    for name, fs in frame_scores.items():
        l = gt[name]
        m = min(len(l), len(fs))
        s, l = fs[:m], l[:m]
        all_s.append(s)
        all_l.append(l)
        per_seq[name] = per_video_auc(s, l)
    s, l = np.concatenate(all_s), np.concatenate(all_l)
    ok = ~np.isnan(s)
    s, l = s[ok], l[ok]
    out = {k: float("nan") for k in METRIC_KEYS}
    if len(np.unique(l)) >= 2:
        out["auc"] = float(roc_auc_score(l, s))
        out["pr_auc"] = float(average_precision_score(l, s))
        out["eer"] = compute_eer(l, s)
    valid = [a for a in per_seq.values() if not np.isnan(a)]
    out["macro_auc"] = float(np.mean(valid)) if valid else float("nan")
    out["per_seq"] = per_seq
    return (out, (s, l)) if return_pooled else out


def finalize(per_seed):
    """Mean +- std over seeds; per-video AUC averaged over seeds."""
    mean_std = {}
    for k in METRIC_KEYS:
        v = [m[k] for m in per_seed if not np.isnan(m[k])]
        mean_std[k] = (float(np.mean(v)), float(np.std(v))) if v else (np.nan, np.nan)
    per_seq = {}
    for n in sorted(set().union(*[set(m["per_seq"]) for m in per_seed])):
        v = [m["per_seq"][n] for m in per_seed if not np.isnan(m["per_seq"].get(n, np.nan))]
        per_seq[n] = float(np.mean(v)) if v else float("nan")
    return {"mean_std": mean_std, "per_seq_auc": per_seq,
            "per_seed": [{k: m[k] for k in METRIC_KEYS} for m in per_seed]}
