"""Evaluate every locked model on exactly the same images in a single evaluation pass."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import CLASSES, build_transform
from images import load_image
from train import CONFIGS, DEVICE, OUT, ROOT, file_sha, name


def load_models():
    rows = json.loads((OUT / "models.json").read_text())
    expected = [name(mode, n, aug, s) for mode, n, aug in CONFIGS for s in range(3)]
    if [r["condition"] for r in rows] != expected:
        raise ValueError("Incomplete or reordered model grid")
    models = []
    for r in rows:
        path = ROOT / r["path"]
        if file_sha(path) != r["sha256"]:
            raise ValueError(f"Checkpoint changed: {path}")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        net = resnet18(weights=None)
        net.fc = nn.Linear(net.fc.in_features, len(CLASSES))
        net.load_state_dict(saved["state_dict"])
        models.append(net.eval().to(DEVICE))
    return rows, models


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    lock = json.loads((OUT / "protocol.json").read_text())
    if "conflicting_external_ids" not in lock:
        raise ValueError("Complete the final duplicate audit before evaluation")
    for path, key in [
        (OUT / "manifest.csv", "manifest_sha256"),
        (ROOT / "splits/split.csv", "input_split_sha256"),
        (ROOT / "splits/subsets.json", "subsets_sha256"),
    ]:
        if file_sha(path) != lock[key]:
            raise ValueError(f"Changed locked file: {path}")
    with (OUT / "manifest.csv").open(encoding="utf-8") as f:
        samples = list(csv.DictReader(f))
    if len({r["sample_id"] for r in samples}) != len(samples):
        raise ValueError("Duplicate sample identity")
    rows, models = load_models()
    transform = build_transform(False)
    out = OUT / "predictions.csv"
    temp = out.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "condition",
                "mode",
                "images_per_class",
                "augment",
                "seed",
                "domain",
                "sample_id",
                "source_id",
                "true",
                "pred",
            ]
        )
        for start in range(0, len(samples), 32):
            batch = samples[start : start + 32]
            tensors = []
            for r in batch:
                im = load_image(r)
                digest = hashlib.sha256(
                    str(im.size).encode() + im.tobytes()
                ).hexdigest()
                if digest != r["pixel_digest"]:
                    raise ValueError(f"Locked image changed: {r['sample_id']}")
                tensors.append(transform(im))
            x = torch.stack(tensors).to(DEVICE)
            # Evaluate each full model so imported checkpoints need not share a backbone.
            for rec, model in zip(rows, models):
                pred = model(x).argmax(1).tolist()
                writer.writerows(
                    [
                        rec["condition"],
                        rec["mode"],
                        rec["n"],
                        int(rec["augment"]),
                        rec["seed"],
                        r["domain"],
                        r["sample_id"],
                        r["source_id"],
                        r["label"],
                        CLASSES[p],
                    ]
                    for r, p in zip(batch, pred)
                )
            if start % 512 == 0:
                print("evaluated", start, "/", len(samples), flush=True)
    temp.replace(out)
    print("complete", len(samples) * len(models), "predictions", flush=True)


if __name__ == "__main__":
    main()
