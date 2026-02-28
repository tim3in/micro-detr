#!/usr/bin/env python3
from __future__ import annotations

import argparse

import torch

from src.models.microdet import MicroDET, MicroDETConfig


class ExportWrapper(torch.nn.Module):
    def __init__(self, model: MicroDET):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out["pred_logits"], out["pred_boxes"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", required=False)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = MicroDET(MicroDETConfig(**ckpt["model_cfg"]))
    model.load_state_dict(ckpt["model"])
    model.eval()

    dummy = torch.randn(1, 3, model.cfg.input_size, model.cfg.input_size)
    wrapper = ExportWrapper(model)
    torch.onnx.export(
        wrapper,
        dummy,
        args.output,
        input_names=["images"],
        output_names=["pred_logits", "pred_boxes"],
        opset_version=13,
        dynamic_axes={"images": {0: "batch"}},
    )
    print(f"Exported {args.output}")


if __name__ == "__main__":
    main()
