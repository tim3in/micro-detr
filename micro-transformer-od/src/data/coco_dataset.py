from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
from pycocotools.coco import COCO
from torch.utils.data import Dataset
from torchvision.io import read_image
from torchvision.transforms.functional import resize


class COCODataset(Dataset):
    def __init__(self, images_dir: str, ann_file: str, image_size: int = 96, transforms=None):
        self.images_dir = Path(images_dir)
        self.coco = COCO(ann_file)
        self.ids = list(self.coco.imgs.keys())
        self.image_size = image_size
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        img_id = self.ids[idx]
        meta = self.coco.loadImgs([img_id])[0]
        path = self.images_dir / meta["file_name"]
        image = read_image(str(path)).float() / 255.0
        h, w = image.shape[1:]
        image = resize(image, [self.image_size, self.image_size])

        ann_ids = self.coco.getAnnIds(imgIds=[img_id])
        anns = self.coco.loadAnns(ann_ids)
        boxes, labels = [], []
        for a in anns:
            x, y, bw, bh = a["bbox"]
            boxes.append([(x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h])
            labels.append(a["category_id"])
        if not boxes:
            boxes = [[0.5, 0.5, 0.01, 0.01]]
            labels = [0]

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.long),
            "image_id": torch.tensor([img_id]),
        }
        if self.transforms is not None:
            image, target = self.transforms(image, target)
        return image, target
