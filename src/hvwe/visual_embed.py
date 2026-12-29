"""Compact L2-normalized visual embeddings for detection crops."""
from __future__ import annotations

from typing import Optional

import numpy as np

_BACKBONE = None
_BACKBONE_NAME = "uninitialized"


def backbone_name() -> str:
    _ensure_backbone()
    return _BACKBONE_NAME


def embed_crop(bgr: np.ndarray, bbox: Optional[tuple] = None) -> np.ndarray:
    """Return a non-zero L2-normalized embedding for one crop."""
    crop = _crop(bgr, bbox)
    _ensure_backbone()
    if _BACKBONE is None:
        vec = _fallback_descriptor(crop)
    else:
        vec = _BACKBONE(crop)
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(vec))
    if n < 1e-6:
        vec = _fallback_descriptor(crop)
        n = float(np.linalg.norm(vec))
    return (vec / max(n, 1e-6)).astype(np.float32)


def _crop(bgr: np.ndarray, bbox: Optional[tuple]) -> np.ndarray:
    img = np.asarray(bgr)
    if img.ndim != 3 or img.size == 0:
        return np.zeros((8, 8, 3), dtype=np.uint8)
    if bbox is None:
        return img
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox[:4]]
    x1, x2 = max(0, min(w - 1, x1)), max(1, min(w, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(1, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return img
    return img[y1:y2, x1:x2]


def _ensure_backbone() -> None:
    global _BACKBONE, _BACKBONE_NAME
    if _BACKBONE_NAME != "uninitialized":
        return
    _BACKBONE = None
    _BACKBONE_NAME = "fallback-descriptor"
    try:
        import torch
    except Exception:
        return
    if torch.cuda.is_available():
        try:
            model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
            model.eval().cuda()
            _BACKBONE = lambda crop: _torch_embed(model, crop, size=224, cuda=True)
            _BACKBONE_NAME = "dinov2_vits14"
            return
        except Exception:
            pass
    try:
        import torchvision
        weights = torchvision.models.MobileNet_V3_Small_Weights.DEFAULT
        model = torchvision.models.mobilenet_v3_small(weights=weights)
        model.classifier = torch.nn.Identity()
        model.eval()
        _BACKBONE = lambda crop: _torch_embed(model, crop, size=224, cuda=False)
        _BACKBONE_NAME = "mobilenet_v3_small"
    except Exception:
        _BACKBONE = None
        _BACKBONE_NAME = "fallback-descriptor"


def _torch_embed(model, crop: np.ndarray, size: int, cuda: bool) -> np.ndarray:
    import torch

    img = np.asarray(crop, dtype=np.float32)
    if img.ndim != 3:
        img = np.zeros((size, size, 3), dtype=np.float32)
    # Nearest resize without requiring cv2 in unit tests.
    ys = (np.linspace(0, img.shape[0] - 1, size)).astype(np.int32)
    xs = (np.linspace(0, img.shape[1] - 1, size)).astype(np.int32)
    img = img[ys][:, xs]
    if img.shape[-1] == 3:
        img = img[:, :, ::-1]  # BGR to RGB
    ten = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1) / 255.0)).unsqueeze(0)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    ten = (ten - mean) / std
    if cuda:
        ten = ten.cuda()
        model = model.cuda()
    with torch.no_grad():
        out = model(ten)
    if isinstance(out, (tuple, list)):
        out = out[0]
    return out.detach().float().cpu().numpy().reshape(-1)


def _fallback_descriptor(crop: np.ndarray) -> np.ndarray:
    """Deterministic color-layout descriptor used when no pretrained backbone loads."""
    img = np.asarray(crop, dtype=np.float32)
    if img.ndim != 3 or img.size == 0:
        img = np.ones((8, 8, 3), dtype=np.float32)
    small = img
    ys = np.linspace(0, img.shape[0] - 1, 8).astype(np.int32)
    xs = np.linspace(0, img.shape[1] - 1, 8).astype(np.int32)
    small = img[ys][:, xs]
    hist = []
    for c in range(3):
        h, _ = np.histogram(small[:, :, c], bins=8, range=(0, 255))
        hist.append(h.astype(np.float32))
    layout = small.mean(axis=2).reshape(-1) / 255.0
    vec = np.concatenate(hist + [layout.astype(np.float32)])
    if float(np.linalg.norm(vec)) < 1e-6:
        vec = np.ones_like(vec)
    return vec
