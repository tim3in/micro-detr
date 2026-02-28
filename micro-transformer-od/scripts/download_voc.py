#!/usr/bin/env python3
import argparse
from pathlib import Path
from torchvision.datasets import VOCDetection


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Pascal VOC 2007+2012")
    parser.add_argument("--root", type=str, default="data/VOCdevkit")
    args = parser.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    for year in ["2007", "2012"]:
        for image_set in ["train", "val"]:
            print(f"Downloading VOC {year} {image_set}")
            VOCDetection(root=str(root), year=year, image_set=image_set, download=True)


if __name__ == "__main__":
    main()
