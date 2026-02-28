# micro-transformer-od (MicroDET / μDET)

MicroDET is a **DETR-style set-prediction detector** designed for **MCU-first constraints** (Cortex-M4/M7 class): low SRAM, low flash, INT8 deployment with TFLite Micro.

> Research integrity note: this repository presents a practical, constrained DETR-like architecture and workflow inspired by DETR/RF-DETR ideas. It is not claimed as state-of-the-art.

## Highlights
- Input: 96x96 RGB (optional 64x64)
- Patch embedding via strided Conv2D (default patch=8 → 12×12 tokens)
- Patch-Linear Encoder (mixer-style blocks, no full self-attention)
- Cross-scale token aggregation (fine + coarse tokens)
- One-layer Micro-DETR decoder (standard cross-attention or linear attention)
- Set prediction with Hungarian matching (class + L1 + GIoU)
- QAT option + PTQ export to TFLite INT8
- TFLite Micro desktop/embedded C++ example

## Repository Layout
```text
micro-transformer-od/
  README.md
  requirements.txt
  configs/
  data/
  scripts/
    download_voc.py
    convert_to_coco.py
    smoke_test.sh
  src/
    models/
      microdet.py
      matcher.py
      losses.py
    data/
      voc_dataset.py
      coco_dataset.py
      transforms.py
    utils/
      box_ops.py
      metrics.py
      memory.py
      misc.py
    train.py
    eval.py
    export_onnx.py
    export_tflite.py
    quantize_tflite.py
    visualize.py
  notebooks/
    01_training_and_viz.ipynb
  deployment/
    tflite_micro/
      platformio.ini
      src/
        main.cpp
        model_data.cc
        model_data.h
      README.md
```

## Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data
### VOC (auto-download helper)
```bash
python scripts/download_voc.py --root data/VOCdevkit
```

### Convert custom annotation to COCO-like JSON
```bash
python scripts/convert_to_coco.py --images-dir data/images --labels-dir data/labels --output data/custom_coco.json
```

## Quickstart Training
```bash
python src/train.py \
  --config configs/microdet_tiny.yaml \
  --dataset toy \
  --epochs 2 \
  --output-dir outputs/run_toy
```

Train on VOC:
```bash
python src/train.py --config configs/microdet_tiny.yaml --dataset voc --data-root data/VOCdevkit --output-dir outputs/run_voc
```

Enable QAT + distillation:
```bash
python src/train.py \
  --config configs/microdet_tiny.yaml \
  --dataset voc \
  --qat \
  --distill \
  --teacher-cache outputs/teacher_logits.npz \
  --output-dir outputs/run_qat_distill
```

## Evaluation
```bash
python src/eval.py \
  --config configs/microdet_tiny.yaml \
  --checkpoint outputs/run_toy/best.pt \
  --dataset toy
```

Metrics reported:
- mAP@0.5
- mAP@[.5:.95] (fallback approximation if pycocotools is unavailable)
- params, FLOPs, activation SRAM estimate
- latency on PyTorch CPU and TFLite runtime (if tflite model provided)

## Visualization
```bash
python src/visualize.py \
  --checkpoint outputs/run_toy/best.pt \
  --config configs/microdet_tiny.yaml \
  --dataset toy \
  --output-dir outputs/viz
```

Outputs:
- training curve plots (cls/l1/giou/total)
- qualitative predictions with query scores

## Export + Quantization
### PyTorch -> ONNX
```bash
python src/export_onnx.py \
  --checkpoint outputs/run_toy/best.pt \
  --config configs/microdet_tiny.yaml \
  --output outputs/microdet.onnx
```

### ONNX -> TFLite float
```bash
python src/export_tflite.py \
  --onnx outputs/microdet.onnx \
  --saved-model-dir outputs/saved_model \
  --tflite outputs/microdet_fp32.tflite
```

### PTQ INT8
```bash
python src/quantize_tflite.py \
  --saved-model-dir outputs/saved_model \
  --output outputs/microdet_int8.tflite \
  --dataset toy
```

## TFLite Micro Deployment
See `deployment/tflite_micro/README.md`.

Quick desktop build (simulated MCU path):
```bash
cd deployment/tflite_micro
pio run -e native
```

## Reproducibility + Ablations
Use `src/train.py` flags:
- `--num-queries`
- `--attn-type {standard,linear}`
- `--embed-dim`
- `--num-blocks`
- `--distill`
- `--qat`

Example ablation command:
```bash
python src/train.py --config configs/microdet_tiny.yaml --dataset toy --num-queries 15 --attn-type linear --embed-dim 48 --num-blocks 3 --output-dir outputs/abl_linear
```

## MCU Constraints Tracking
`src/utils/memory.py` provides rough peak activation SRAM estimation and model-size printouts.
Use `src/eval.py` to print:
- estimated peak activation bytes
- parameter bytes (FP32/INT8)
- runtime latency summary

## Smoke Test (1-epoch end-to-end)
```bash
bash scripts/smoke_test.sh
```
