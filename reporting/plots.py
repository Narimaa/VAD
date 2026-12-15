import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({
    "font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.dpi": 300,
})

STYLES = [("adversarial", "#d62728", "Adversarial"), ("plain", "#1f77b4", "Plain")]


def plot_loss_curves(r, fig_dir):
    """Figure: training curves of L_AE1 and L_AE2 (mean ± std over seeds)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in zip(axes, ["L_AE1", "L_AE2"], [r"$L_{AE_1}$", r"$L_{AE_2}$"]):
        for mode, color, label in STYLES:
            if mode not in r:
                continue
            h = np.array([x[key] for x in r[mode]["history"]])
            mean, std = h.mean(0), h.std(0)
            ep = np.arange(1, len(mean) + 1)
            ax.plot(ep, mean, color=color, lw=2, label=label)
            ax.fill_between(ep, mean - std, mean + std, color=color, alpha=0.2)
        ax.set_xlabel("Epoch")
        ax.set_title(title)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Loss")
    fig.tight_layout()
    fig.savefig(fig_dir / "loss_curves.pdf")
    plt.close(fig)
    print(f"  Saved: {fig_dir / 'loss_curves.pdf'}")


def plot_roc(r, fig_dir):
    """Figure: pooled ROC curves (mean ± std over seeds on a common FPR grid)."""
    grid = np.linspace(0, 1, 501)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for mode, color, label in STYLES:
        if mode not in r:
            continue
        tprs = np.array([np.interp(grid, f, t) for f, t in r[mode]["curves"]])
        mean, std = tprs.mean(0), tprs.std(0)
        auc = r[mode]["mean_std"]["auc"][0]
        ax.plot(grid, mean, color=color, lw=2, label=f"{label} (AUC={auc:.3f})")
        ax.fill_between(grid, np.clip(mean - std, 0, 1), np.clip(mean + std, 0, 1),
                        color=color, alpha=0.2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "roc_auc.pdf")
    plt.close(fig)
    print(f"  Saved: {fig_dir / 'roc_auc.pdf'}")
