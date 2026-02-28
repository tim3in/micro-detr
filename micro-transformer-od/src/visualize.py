#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.models.microdet import MicroDET, MicroDETConfig
from src.train import ToyDetDataset
from src.utils.box_ops import box_cxcywh_to_xyxy
from src.utils.misc import ensure_dir, load_yaml


def draw_boxes(img: np.ndarray, boxes: np.ndarray, labels: np.ndarray, scores: np.ndarray, out_path: Path):
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(np.transpose(img, (1, 2, 0)))
    h, w = img.shape[1:]
    for b, l, s in zip(boxes, labels, scores):
        x0, y0, x1, y1 = b
        rect = plt.Rectangle((x0 * w, y0 * h), (x1 - x0) * w, (y1 - y0) * h, fill=False, edgecolor="lime", linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x0 * w, y0 * h, f"q{l}:{s:.2f}", color="yellow", fontsize=7)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", default="toy")
    p.add_argument("--output-dir", default="outputs/viz")
    args = p.parse_args()

    _ = load_yaml(args.config)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = MicroDET(MicroDETConfig(**ckpt["model_cfg"]))
    model.load_state_dict(ckpt["model"])
    model.eval()

    out_dir = ensure_dir(args.output_dir)
    hist_file = Path(args.checkpoint).parent / "history.json"
    if hist_file.exists():
        hist = json.loads(hist_file.read_text())
        fig, ax = plt.subplots(1, 1, figsize=(6, 4))
        for k in ["loss_cls", "loss_bbox", "loss_giou", "loss_total"]:
            ax.plot([h[k] for h in hist], label=k)
        ax.legend()
        ax.set_title("Training losses")
        ax.set_xlabel("epoch")
        fig.tight_layout()
        fig.savefig(out_dir / "curves.png", dpi=150)
        plt.close(fig)

    ds = ToyDetDataset(n=8, image_size=model.cfg.input_size, num_classes=min(3, model.cfg.num_classes), transforms=None)
    with torch.no_grad():
        for i in range(4):
            image, _ = ds[i]
            out = model(image.unsqueeze(0))
            prob = out["pred_logits"][0].softmax(-1)
            scores, labels = prob[:, :-1].max(dim=-1)
            boxes = box_cxcywh_to_xyxy(out["pred_boxes"][0]).clamp(0, 1)
            keep = scores > 0.2
            draw_boxes(image.numpy(), boxes[keep].numpy(), labels[keep].numpy(), scores[keep].numpy(), out_dir / f"pred_{i}.png")


if __name__ == "__main__":
    main()
