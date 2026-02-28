from __future__ import annotations

from typing import Dict, Tuple

import torch
import torchvision.transforms.functional as F


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image: torch.Tensor, target: Dict) -> Tuple[torch.Tensor, Dict]:
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class RandomHorizontalFlip:
    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, image: torch.Tensor, target: Dict):
        if torch.rand(1).item() < self.p:
            image = torch.flip(image, dims=[2])
            boxes = target["boxes"].clone()
            boxes[:, 0] = 1.0 - boxes[:, 0]
            target["boxes"] = boxes
        return image, target


class ColorJitterTorch:
    def __init__(self, brightness: float = 0.2, contrast: float = 0.2, saturation: float = 0.2):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation

    def __call__(self, image: torch.Tensor, target: Dict):
        b = 1.0 + (torch.rand(1).item() * 2 - 1) * self.brightness
        c = 1.0 + (torch.rand(1).item() * 2 - 1) * self.contrast
        s = 1.0 + (torch.rand(1).item() * 2 - 1) * self.saturation
        image = F.adjust_brightness(image, b)
        image = F.adjust_contrast(image, c)
        image = F.adjust_saturation(image, s)
        return image.clamp(0, 1), target


def make_transforms(train: bool = True):
    if train:
        return Compose([RandomHorizontalFlip(), ColorJitterTorch()])
    return Compose([])
