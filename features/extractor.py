import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

from .optical_flow import compute_flow_hsv


def build_resnet18(device, pretrained=True):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.resnet18(weights=weights)
    m.fc = nn.Identity()
    m.eval()
    for p in m.parameters():
        p.requires_grad = False
    return m.to(device)


def build_transform(size):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


class FeatureExtractor:
    """Frozen ResNet-18 applied to RGB frames (appearance) and Farneback-flow images
    (motion). Features are multi-scale average-pooled and cached in half precision."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = cfg.device
        self.resnet = build_resnet18(cfg.device, pretrained=not cfg.random_backbone)
        self.transform = build_transform(cfg.img_size)

    @torch.no_grad()
    def multiscale(self, x):
        """Last residual block (512x7x7), adaptively average-pooled at several scales."""
        r = self.resnet
        h = r.maxpool(r.relu(r.bn1(r.conv1(x))))
        h = r.layer4(r.layer3(r.layer2(r.layer1(h))))
        parts = []
        for s in self.cfg.patch_scales:
            f = F.adaptive_avg_pool2d(h, (s, s))
            parts.append(f.reshape(f.size(0), -1))
        return torch.cat(parts, dim=-1)

    @torch.no_grad()
    def extract(self, frames, bs=64):
        """frames: (N,H,W) uint8 grayscale. Returns (N, 2*D) = [appearance ; motion]."""
        N = len(frames)
        H, W = frames.shape[1:3]
        out = []
        for i in range(0, N, bs):
            idx = range(i, min(i + bs, N))
            rgb = torch.stack([self.transform(Image.fromarray(frames[j]).convert("RGB"))
                               for j in idx])
            flow = torch.stack([self.transform(Image.fromarray(
                np.zeros((H, W, 3), np.uint8) if j == 0       # zero flow for the first frame
                else compute_flow_hsv(frames[j - 1], frames[j]))) for j in idx])
            f_app = self.multiscale(rgb.to(self.device)).cpu()
            f_mot = self.multiscale(flow.to(self.device)).cpu()
            out.append(torch.cat([f_app, f_mot], dim=-1))
        return torch.cat(out, 0)

    def get_sequence_features(self, ds, split, name):
        """Features are extracted once and cached on disk (fp16)."""
        cache_dir = self.cfg.cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        tag = "_".join(str(s) for s in self.cfg.patch_scales)
        f = cache_dir / f"{ds.cache_key(split, name)}_sm_ms{tag}_fp16.pt"
        if f.exists():
            return torch.load(f, map_location="cpu").float()
        feats = self.extract(ds.load_frames(split, name))
        torch.save(feats.half(), f)
        return feats
