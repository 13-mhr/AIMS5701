"""Run or resume the predeclared 15-condition checkpoint grid on one GPU."""

import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import Compose

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import (
    CLASSES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_transform,
    load_split,
    load_subset,
)
from src.models import build_resnet
from src.train import macro_f1

OUT = ROOT / "results/cross"
CHECKS = OUT / "checkpoints"
CONFIGS = [
    ("frozen", 10, False),
    ("frozen", 200, False),
    ("frozen", 200, True),
    ("layer4", 200, False),
    ("layer4", 200, True),
]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.environ["TORCH_HOME"] = str(ROOT / "data/cross_cache/torch")


def name(mode, n, aug, seed):
    return f"{mode}_n{n}_{'aug' if aug else 'noaug'}_s{seed}"


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checkpoint(mode, n, aug, seed):
    old = ROOT / "results" / f"resnet_seed{seed}_n{n}_{'aug' if aug else 'noaug'}.pt"
    if mode == "frozen" and old.exists():
        return old
    return CHECKS / (name(mode, n, aug, seed) + ".pt")


def load_pixels(samples):
    resize = build_transform(False).transforms[0]
    images = []
    for relative, _ in samples:
        with Image.open(ROOT / relative) as im:
            images.append(resize(im.convert("RGB")))
    return images


def pixels(images, ids, aug=None):
    array = np.stack([np.asarray(aug(images[i]) if aug else images[i]) for i in ids])
    batch = torch.from_numpy(array).to(DEVICE).permute(0, 3, 1, 2).float().div_(255)
    mean = batch.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = batch.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return batch.sub_(mean).div_(std)


def prefix(model, mode, x):
    with torch.no_grad():
        x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        x = model.layer3(model.layer2(model.layer1(x)))
        if mode == "frozen":
            x = model.avgpool(model.layer4(x)).flatten(1)
        return x


def head(model, mode, x):
    if mode == "layer4":
        x = model.avgpool(model.layer4(x)).flatten(1)
    return model.fc(x)


def cache(model, mode, images):
    return torch.cat(
        [
            prefix(model, mode, pixels(images, range(i, min(i + 32, len(images)))))
            for i in range(0, len(images), 32)
        ]
    )


def train(mode, n, augment, seed, dest):
    start = time.perf_counter()
    random.seed(seed)
    torch.manual_seed(seed)
    samples = load_subset(seed, n)
    valid = load_split("val")
    images = load_pixels(samples)
    y = torch.tensor([v for _, v in samples], device=DEVICE)
    vy = torch.tensor([v for _, v in valid], device=DEVICE)
    model = build_resnet().to(DEVICE).eval()
    params = [{"params": model.fc.parameters(), "lr": 1e-2}]
    if mode == "layer4":
        model.layer4.requires_grad_(True)
        params.append({"params": model.layer4.parameters(), "lr": 1e-4})
    optimizer = torch.optim.AdamW(params, weight_decay=1e-4)
    augment_image = Compose(build_transform(True).transforms[1:-2])
    features = None if augment else cache(model, mode, images)
    validation = cache(model, mode, load_pixels(valid))
    loader = DataLoader(range(len(y)), batch_size=32, shuffle=True)
    vloader = DataLoader(range(len(vy)), batch_size=32)
    best = -1
    history = []
    best_state = None
    for epoch in range(1, 41):
        model.fc.train()
        for ids in loader:
            x = (
                prefix(model, mode, pixels(images, ids.tolist(), augment_image))
                if augment
                else features[ids]
            )
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(head(model, mode, x), y[ids])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat(
                [head(model, mode, validation[ids]).argmax(1) for ids in vloader]
            )
        score = macro_f1(pred.cpu(), vy.cpu())
        history.append({"epoch": epoch, "val_macro_f1": score})
        if score > best:
            best, best_epoch = score, epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        if epoch - best_epoch >= 8:
            break
    elapsed = time.perf_counter() - start
    record = dict(
        model="resnet" if mode == "frozen" else mode,
        seed=seed,
        images_per_class=n,
        augment=augment,
        best_epoch=best_epoch,
        best_val_macro_f1=best,
        history=history,
        classes=CLASSES,
        state_dict=best_state,
        elapsed_seconds=elapsed,
        device=torch.cuda.get_device_name() if DEVICE.type == "cuda" else "CPU",
    )
    tmp = dest.with_suffix(".tmp")
    torch.save(record, tmp)
    tmp.replace(dest)
    print(
        dest.stem,
        "best",
        best_epoch,
        round(best, 4),
        "seconds",
        round(elapsed, 1),
        flush=True,
    )


def main():
    CHECKS.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    records = []
    for mode, n, aug in CONFIGS:
        for seed in range(3):
            path = checkpoint(mode, n, aug, seed)
            if not path.exists():
                print("Training", path.stem, flush=True)
                train(mode, n, aug, seed, path)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            assert (
                saved["seed"],
                saved["images_per_class"],
                saved["augment"],
                saved["classes"],
                saved["model"],
            ) == (seed, n, aug, CLASSES, "resnet" if mode == "frozen" else mode)
            records.append(
                dict(
                    condition=name(mode, n, aug, seed),
                    mode=mode,
                    n=n,
                    augment=aug,
                    seed=seed,
                    path=path.relative_to(ROOT).as_posix(),
                    sha256=file_sha(path),
                    best_epoch=saved["best_epoch"],
                    best_val=saved["best_val_macro_f1"],
                    seconds=saved.get("elapsed_seconds"),
                    device=saved.get("device"),
                )
            )
            del saved
    (OUT / "models.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
