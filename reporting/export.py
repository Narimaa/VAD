import json
from pathlib import Path

import numpy as np


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    if isinstance(o, Path):
        return str(o)
    return o


def save_metrics(results, cfg):
    """Dump config + results (without ROC curves) to <out_dir>/metrics.json."""
    dump = {f: {m: {k: v for k, v in r.items() if k != "curves"} for m, r in res.items()}
            for f, res in results.items()}
    path = cfg.out_dir / "metrics.json"
    with open(path, "w") as fh:
        json.dump(to_jsonable({"config": cfg.to_dict(), "results": dump}), fh, indent=1)
    print(f"\n  Metrics: {path}")
