from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor, resize

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]
VOC_CLASS_TO_ID = {c: i for i, c in enumerate(VOC_CLASSES)}


class VOCDataset(Dataset):
    def __init__(self, root: str, year: str = "2007", split: str = "train", image_size: int = 96, transforms=None):
        self.root = Path(root)
        self.image_size = image_size
        self.transforms = transforms
        base = self.root / f"VOC{year}"
        split_file = base / "ImageSets" / "Main" / f"{split}.txt"
        self.ids = split_file.read_text().strip().splitlines()
        self.img_dir = base / "JPEGImages"
        self.ann_dir = base / "Annotations"

    def __len__(self) -> int:
        return len(self.ids)

    def _parse_xml(self, ann_path: Path, w: int, h: int) -> Tuple[torch.Tensor, torch.Tensor]:
        tree = ET.parse(ann_path)
        root = tree.getroot()
        boxes, labels = [], []
        for obj in root.findall("object"):
            name = obj.find("name").text
            if name not in VOC_CLASS_TO_ID:
                continue
            bnd = obj.find("bndbox")
            xmin = float(bnd.find("xmin").text) / w
            ymin = float(bnd.find("ymin").text) / h
            xmax = float(bnd.find("xmax").text) / w
            ymax = float(bnd.find("ymax").text) / h
            cx = (xmin + xmax) * 0.5
            cy = (ymin + ymax) * 0.5
            bw = xmax - xmin
            bh = ymax - ymin
            boxes.append([cx, cy, bw, bh])
            labels.append(VOC_CLASS_TO_ID[name])
        if not boxes:
            boxes = [[0.5, 0.5, 0.01, 0.01]]
            labels = [0]
        return torch.tensor(boxes, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        img_id = self.ids[idx]
        img = Image.open(self.img_dir / f"{img_id}.jpg").convert("RGB")
        w, h = img.size
        image = pil_to_tensor(img).float() / 255.0
        image = resize(image, [self.image_size, self.image_size])
        boxes, labels = self._parse_xml(self.ann_dir / f"{img_id}.xml", w, h)
        target = {"boxes": boxes, "labels": labels, "image_id": torch.tensor([idx])}
        if self.transforms is not None:
            image, target = self.transforms(image, target)
        return image, target
