#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.coco_dataset import COCODataset
from src.data.transforms import make_transforms
from src.data.voc_dataset import VOCDataset
from src.models.losses import SetCriterion, distillation_loss
from src.models.matcher import HungarianMatcher
from src.models.microdet import MicroDET, MicroDETConfig
from src.utils.misc import ensure_dir, load_yaml, set_seed


class ToyDetDataset(Dataset):
    def __init__(self, n: int = 128, image_size: int = 96, num_classes: int = 3, transforms=None):
        self.n = n
        self.image_size = image_size
        self.num_classes = num_classes
        self.transforms = transforms

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(idx)
        image = np.zeros((3, self.image_size, self.image_size), dtype=np.float32)
        cx, cy = rng.uniform(0.2, 0.8, size=2)
        w, h = rng.uniform(0.1, 0.4, size=2)
        label = int(rng.integers(0, self.num_classes))

        x0 = int((cx - w / 2) * self.image_size)
        y0 = int((cy - h / 2) * self.image_size)
        x1 = int((cx + w / 2) * self.image_size)
        y1 = int((cy + h / 2) * self.image_size)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(self.image_size - 1, x1), min(self.image_size - 1, y1)
        image[:, y0:y1, x0:x1] = rng.uniform(0.4, 1.0, size=(3, 1, 1)).astype(np.float32)

        image_t = torch.from_numpy(image)
        target = {
            "boxes": torch.tensor([[cx, cy, w, h]], dtype=torch.float32),
            "labels": torch.tensor([label], dtype=torch.long),
            "image_id": torch.tensor([idx]),
        }
        if self.transforms is not None:
            image_t, target = self.transforms(image_t, target)
        return image_t, target


def collate_fn(batch):
    images = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    return images, targets


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--dataset", type=str, default="toy", choices=["toy", "voc", "coco"])
    p.add_argument("--data-root", type=str, default="data")
    p.add_argument("--ann-file", type=str, default="")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--output-dir", type=str, default="outputs/run")
    p.add_argument("--num-queries", type=int, default=None)
    p.add_argument("--attn-type", type=str, choices=["standard", "linear"], default=None)
    p.add_argument("--embed-dim", type=int, default=None)
    p.add_argument("--num-blocks", type=int, default=None)
    p.add_argument("--qat", action="store_true")
    p.add_argument("--distill", action="store_true")
    p.add_argument("--teacher-cache", type=str, default="")
    return p.parse_args()


def maybe_build_teacher_cache(path: Path, loader: DataLoader, num_queries: int, num_classes: int):
    if path.exists():
        return np.load(path, allow_pickle=True)
    outputs = {}
    for i, (images, _) in enumerate(loader):
        b = images.shape[0]
        logits = np.random.randn(b, num_queries, num_classes + 1).astype(np.float32) * 0.5
        outputs[str(i)] = logits
    np.savez(path, **outputs)
    return np.load(path, allow_pickle=True)


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    set_seed(cfg["seed"])
    out_dir = ensure_dir(args.output_dir)

    model_cfg = cfg["model"].copy()
    if args.num_queries is not None:
        model_cfg["num_queries"] = args.num_queries
    if args.attn_type is not None:
        model_cfg["attn_type"] = args.attn_type
    if args.embed_dim is not None:
        model_cfg["embed_dim"] = args.embed_dim
    if args.num_blocks is not None:
        model_cfg["num_blocks"] = args.num_blocks

    model = MicroDET(MicroDETConfig(**model_cfg))
    device = torch.device(cfg["train"].get("device", "cpu"))
    model.to(device)

    if args.qat:
        model.qconfig = torch.ao.quantization.get_default_qat_qconfig("fbgemm")
        torch.ao.quantization.prepare_qat(model, inplace=True)

    tfm = make_transforms(train=True)
    if args.dataset == "toy":
        ds = ToyDetDataset(cfg["data"].get("toy_samples", 128), cfg["data"]["image_size"], model_cfg["num_classes"], transforms=tfm)
    elif args.dataset == "voc":
        ds = VOCDataset(root=args.data_root, year="2007", split="train", image_size=cfg["data"]["image_size"], transforms=tfm)
    else:
        ds = COCODataset(images_dir=args.data_root, ann_file=args.ann_file, image_size=cfg["data"]["image_size"], transforms=tfm)

    loader = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=cfg["train"]["num_workers"], collate_fn=collate_fn)
    matcher = HungarianMatcher(cfg["train"]["cls_cost"], cfg["train"]["bbox_cost"], cfg["train"]["giou_cost"])
    criterion = SetCriterion(model_cfg["num_classes"], matcher, cfg["train"]["eos_coef"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])

    epochs = args.epochs or cfg["train"]["epochs"]
    hist: List[Dict[str, float]] = []
    teacher_npz = None
    if args.distill:
        cache_path = Path(args.teacher_cache or (out_dir / "teacher_logits.npz"))
        teacher_npz = maybe_build_teacher_cache(cache_path, loader, model_cfg["num_queries"], model_cfg["num_classes"])

    best = 1e9
    for ep in range(epochs):
        model.train()
        running = {"loss_cls": 0.0, "loss_bbox": 0.0, "loss_giou": 0.0, "loss_total": 0.0}
        for it, (images, targets) in enumerate(loader):
            images = images.to(device)
            targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]

            out = model(images)
            losses = criterion(out, targets)
            loss = losses["loss_total"]
            if args.distill and teacher_npz is not None and str(it) in teacher_npz:
                tlog = torch.tensor(teacher_npz[str(it)], device=device)
                loss = loss + 0.2 * distillation_loss(out["pred_logits"], tlog)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["clip_grad"])
            opt.step()

            for k in running:
                running[k] += losses[k].item()

        for k in running:
            running[k] /= max(len(loader), 1)
        hist.append(running)
        print(f"Epoch {ep+1}/{epochs}: {running}")

        ckpt = {"model": model.state_dict(), "config": cfg, "model_cfg": model_cfg}
        torch.save(ckpt, out_dir / "last.pt")
        if running["loss_total"] < best:
            best = running["loss_total"]
            torch.save(ckpt, out_dir / "best.pt")

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)


if __name__ == "__main__":
    main()
