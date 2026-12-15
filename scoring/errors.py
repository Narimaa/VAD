import numpy as np
import torch


@torch.no_grad()
def dual_ae_errors(model, windows, device, bs=512):
    """e1 = ||W - D1(E(W))||_2 ; e2 = ||W - D2(E(D1(E(W))))||_2 (unsquared norms)."""
    model.eval()
    e1s, e2s = [], []
    for i in range(0, windows.size(0), bs):
        w = windows[i:i + bs].to(device)
        w1 = model.D1(model.E(w))
        w2 = model.D2(model.E(w1))
        e1s.append(torch.norm(w - w1, dim=1).cpu())
        e2s.append(torch.norm(w - w2, dim=1).cpu())
    return (torch.cat(e1s).numpy().astype(np.float64),
            torch.cat(e2s).numpy().astype(np.float64))


@torch.no_grad()
def single_ae_errors(model, windows, device, bs=512):
    model.eval()
    return np.concatenate([
        torch.norm(w.to(device) - model.D(model.E(w.to(device))), dim=1).cpu().numpy()
        for w in torch.split(windows, bs)]).astype(np.float64)


def pca_recon_error(pca, X):
    Xc = X - pca.mean_
    rec = (Xc @ pca.components_.T) @ pca.components_
    return np.linalg.norm(Xc - rec, axis=1).astype(np.float64)


@torch.no_grad()
def knn_scores(train_w_dev, X, k, device, chunk=1024):
    """Mean Euclidean distance to the k nearest normal training windows."""
    kk = min(k, train_w_dev.size(0))
    out = []
    for i in range(0, X.size(0), chunk):
        d = torch.cdist(X[i:i + chunk].to(device), train_w_dev)
        out.append(d.topk(kk, dim=1, largest=False).values.mean(1).cpu())
    return torch.cat(out).numpy().astype(np.float64)
