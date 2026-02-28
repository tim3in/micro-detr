from __future__ import annotations

from typing import Dict, List

import numpy as np


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def simple_map(preds: List[Dict], gts: List[Dict], iou_thresholds: List[float] | None = None) -> Dict[str, float]:
    if iou_thresholds is None:
        iou_thresholds = [0.5] + [0.5 + 0.05 * i for i in range(10)]
    aps = []
    for thr in iou_thresholds:
        tp, fp, fn = 0, 0, 0
        for pd, gt in zip(preds, gts):
            used = set()
            for pbox, plabel in zip(pd["boxes"], pd["labels"]):
                matched = False
                for j, (gbox, glabel) in enumerate(zip(gt["boxes"], gt["labels"])):
                    if j in used or plabel != glabel:
                        continue
                    if _iou_xyxy(np.array(pbox), np.array(gbox)) >= thr:
                        matched = True
                        used.add(j)
                        break
                tp += int(matched)
                fp += int(not matched)
            fn += max(0, len(gt["boxes"]) - len(used))
        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        aps.append(precision * recall)
    return {"mAP50": float(aps[0]), "mAP5095": float(np.mean(aps))}
