"""Decode the same image pixels for the audit, network and case figures."""

from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]


def load_image(row):
    with Image.open(ROOT / row["path"]) as image:
        if row["box"]:
            upright = ImageOps.exif_transpose(image)
            expected = (int(row["width"]), int(row["height"]))
            if upright.size != expected:
                raise ValueError(
                    f"Annotation size {expected} differs from {upright.size}: {row['path']}"
                )
            box = tuple(map(int, row["box"].split(",")))
            if not (
                0 <= box[0] < box[2] <= expected[0]
                and 0 <= box[1] < box[3] <= expected[1]
            ):
                raise ValueError(f"Invalid bounding box {box} for {row['path']}")
            return upright.crop(box).convert("RGB")
        return image.convert("RGB")
