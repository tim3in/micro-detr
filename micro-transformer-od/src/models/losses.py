from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from src.utils.box_ops import box_cxcywh_to_xyxy, generalized_box_iou


def _get_src_permutation_idx(indices: List[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
    batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
    src_idx = torch.cat([src for (src, _) in indices])
    return batch_idx, src_idx


class SetCriterion(torch.nn.Module):
    def __init__(self, num_classes: int, matcher, eos_coef: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        empty_weight = torch.ones(num_classes + 1)
        empty_weight[-1] = eos_coef
        self.register_buffer("empty_weight", empty_weight)

    def loss_labels(self, outputs, targets, indices, num_boxes):
        src_logits = outputs["pred_logits"]
        idx = _get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][j] for t, (_, j) in zip(targets, indices)]) if num_boxes > 0 else torch.empty(0, dtype=torch.long, device=src_logits.device)
        target_classes = torch.full(src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device)
        if num_boxes > 0:
            target_classes[idx] = target_classes_o
        return {"loss_cls": F.cross_entropy(src_logits.transpose(1, 2), target_classes, weight=self.empty_weight)}

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        if num_boxes == 0:
            z = outputs["pred_boxes"].sum() * 0
            return {"loss_bbox": z, "loss_giou": z}
        idx = _get_src_permutation_idx(indices)
        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="none").sum() / num_boxes
        giou = generalized_box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes))
        loss_giou = (1 - torch.diag(giou)).sum() / num_boxes
        return {"loss_bbox": loss_bbox, "loss_giou": loss_giou}

    def forward(self, outputs: Dict[str, torch.Tensor], targets: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        indices = self.matcher(outputs, targets)
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = max(num_boxes, 1)
        losses = {}
        losses.update(self.loss_labels(outputs, targets, indices, num_boxes))
        losses.update(self.loss_boxes(outputs, targets, indices, num_boxes))
        losses["loss_total"] = losses["loss_cls"] + 5.0 * losses["loss_bbox"] + 2.0 * losses["loss_giou"]
        return losses


def distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temp: float = 2.0) -> torch.Tensor:
    s = F.log_softmax(student_logits / temp, dim=-1)
    t = F.softmax(teacher_logits / temp, dim=-1)
    return F.kl_div(s, t, reduction="batchmean") * (temp ** 2)
