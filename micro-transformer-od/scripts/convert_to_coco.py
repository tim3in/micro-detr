#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert simple txt labels to COCO JSON")
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--labels-dir", required=True, help="txt files: cls x y w h (normalized)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    output = Path(args.output)

    categories = {}
    coco = {"images": [], "annotations": [], "categories": []}
    ann_id = 1

    image_files = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    for img_id, img_path in enumerate(image_files, start=1):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        coco["images"].append({"id": img_id, "file_name": img_path.name, "width": w, "height": h})

        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            continue

        for line in label_path.read_text().splitlines():
            cls, cx, cy, bw, bh = map(float, line.strip().split())
            cls = int(cls)
            categories.setdefault(cls, f"class_{cls}")

            x = (cx - bw / 2) * w
            y = (cy - bh / 2) * h
            bw_px = bw * w
            bh_px = bh * h

            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cls,
                "bbox": [x, y, bw_px, bh_px],
                "area": bw_px * bh_px,
                "iscrowd": 0,
            })
            ann_id += 1

    coco["categories"] = [{"id": k, "name": v} for k, v in sorted(categories.items())]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(coco, indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
