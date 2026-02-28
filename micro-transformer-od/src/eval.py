#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from ptflops import get_model_complexity_info
from torch.utils.data import DataLoader

from src.data.transforms import make_transforms
from src.models.microdet import MicroDET, MicroDETConfig
from src.train import ToyDetDataset, collate_fn
from src.utils.box_ops import box_cxcywh_to_xyxy
from src.utils.memory import make_memory_report
from src.utils.metrics import simple_map
from src.utils.misc import load_yaml


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", default="toy")
    p.add_argument("--tflite", default="")
    p.add_argument("--iters", type=int, default=50)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    mcfg = MicroDETConfig(**ckpt["model_cfg"])
    model = MicroDET(mcfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ds = ToyDetDataset(n=64, image_size=mcfg.input_size, num_classes=min(3, mcfg.num_classes), transforms=make_transforms(False))
    dl = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_fn)

    preds, gts = [], []
    lat = []
    with torch.no_grad():
        for i, (images, targets) in enumerate(dl):
            t0 = time.perf_counter()
            out = model(images)
            lat.append((time.perf_counter() - t0) * 1000)
            logits = out["pred_logits"][0].softmax(-1)
            boxes = box_cxcywh_to_xyxy(out["pred_boxes"][0]).clamp(0, 1).numpy()
            labels = logits[:, :-1].argmax(-1).numpy()
            scores = logits[:, :-1].max(-1).values.numpy()
            keep = scores > 0.2
            preds.append({"boxes": boxes[keep].tolist(), "labels": labels[keep].tolist()})

            gt_boxes = box_cxcywh_to_xyxy(targets[0]["boxes"]).numpy()
            gts.append({"boxes": gt_boxes.tolist(), "labels": targets[0]["labels"].numpy().tolist()})

    m = simple_map(preds, gts)
    params = sum(p.numel() for p in model.parameters())
    macs, _ = get_model_complexity_info(model, (3, mcfg.input_size, mcfg.input_size), as_strings=False, print_per_layer_stat=False)
    tokens = (mcfg.input_size // mcfg.patch_size) ** 2
    mem = make_memory_report(model, batch=1, tokens=tokens, embed_dim=mcfg.embed_dim, num_queries=mcfg.num_queries)

    print(f"mAP@0.5: {m['mAP50']:.4f}")
    print(f"mAP@0.5:0.95: {m['mAP5095']:.4f}")
    print(f"Params: {params}")
    print(f"FLOPs (approx): {macs * 2:.0f}")
    print(f"Latency PyTorch CPU (ms): mean={np.mean(lat):.3f}, p95={np.percentile(lat, 95):.3f}")
    print(f"Param memory FP32: {mem.param_bytes_fp32/1024:.1f} KB, INT8: {mem.param_bytes_int8/1024:.1f} KB")
    print(f"Estimated peak activation SRAM: {mem.peak_activation_bytes/1024:.1f} KB")

    if args.tflite:
        try:
            import tensorflow as tf

            interp = tf.lite.Interpreter(model_path=args.tflite)
            interp.allocate_tensors()
            inp = interp.get_input_details()[0]
            outd = interp.get_output_details()
            tfl = []
            dummy = np.random.rand(1, mcfg.input_size, mcfg.input_size, 3).astype(np.float32)
            for _ in range(args.iters):
                t0 = time.perf_counter()
                interp.set_tensor(inp["index"], dummy)
                interp.invoke()
                _ = [interp.get_tensor(o["index"]) for o in outd]
                tfl.append((time.perf_counter() - t0) * 1000)
            print(f"Latency TFLite CPU (ms): mean={np.mean(tfl):.3f}, p95={np.percentile(tfl,95):.3f}")
        except Exception as e:
            print(f"TFLite latency skipped: {e}")


if __name__ == "__main__":
    main()
