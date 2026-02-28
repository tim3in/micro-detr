#!/usr/bin/env bash
set -euo pipefail

python src/train.py --config configs/microdet_tiny.yaml --dataset toy --epochs 1 --output-dir outputs/smoke
python src/eval.py --config configs/microdet_tiny.yaml --checkpoint outputs/smoke/last.pt --dataset toy
python src/visualize.py --config configs/microdet_tiny.yaml --checkpoint outputs/smoke/last.pt --dataset toy --output-dir outputs/smoke_viz
python src/export_onnx.py --config configs/microdet_tiny.yaml --checkpoint outputs/smoke/last.pt --output outputs/smoke.onnx
