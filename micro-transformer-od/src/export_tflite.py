#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

import tensorflow as tf


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True)
    p.add_argument("--saved-model-dir", required=True)
    p.add_argument("--tflite", required=True)
    args = p.parse_args()

    Path(args.saved_model_dir).mkdir(parents=True, exist_ok=True)
    cmd = [
        "python", "-m", "onnx_tf.cli", "convert", "-i", args.onnx, "-o", args.saved_model_dir
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    converter = tf.lite.TFLiteConverter.from_saved_model(args.saved_model_dir)
    tflite_model = converter.convert()
    Path(args.tflite).write_bytes(tflite_model)
    print(f"Wrote {args.tflite}")


if __name__ == "__main__":
    main()
