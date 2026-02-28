#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf


def representative_data_gen(image_size: int = 96, n: int = 100):
    for i in range(n):
        rng = np.random.default_rng(i)
        arr = rng.random((1, image_size, image_size, 3), dtype=np.float32)
        yield [arr]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--saved-model-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--image-size", type=int, default=96)
    p.add_argument("--dataset", default="toy")
    args = p.parse_args()

    converter = tf.lite.TFLiteConverter.from_saved_model(args.saved_model_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_data_gen(args.image_size)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    model = converter.convert()

    Path(args.output).write_bytes(model)
    print(f"Wrote INT8 model to {args.output}")


if __name__ == "__main__":
    main()
