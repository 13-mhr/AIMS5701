"""Select the fraction of frozen weights on RealWaste validation, then test only the lock."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

import torch
from torchvision.models import resnet18
from images import load_image
from train import cache, head, load_pixels
from train import (
    CLASSES,
    DEVICE,
    OUT,
    ROOT,
    build_transform,
    file_sha,
    load_split,
    macro_f1,
)

DEST = OUT / "weight_mix"
GRID = (0, 25, 50, 75, 100)
SEEDS = (0, 1, 2)


def make_model(seed, pct, registry):
    states = []
    for method in ("layer4", "frozen"):
        entry = registry[f"{method}_n200_noaug_s{seed}"]
        path = ROOT / entry["path"]
        if file_sha(path) != entry["sha256"]:
            raise ValueError(f"Changed checkpoint: {path}")
        states.append(
            torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
        )
    tuned, frozen = states
    state = {}
    for key, value in tuned.items():
        other = frozen[key]
        if torch.equal(value, other) or pct == 0:
            state[key] = value
        elif pct == 100:
            state[key] = other
        elif value.is_floating_point() and key.startswith(("fc.", "layer4.")):
            state[key] = torch.lerp(value, other, pct / 100)
        else:
            raise ValueError(f"Unexpected difference in {key}")
    model = resnet18(weights=None, num_classes=len(CLASSES))
    model.load_state_dict(state)
    return model.eval().to(DEVICE)


def registry():
    return {r["condition"]: r for r in json.loads((OUT / "models.json").read_text())}


def endpoint_hashes(records):
    return {
        key: records[key]["sha256"]
        for seed in SEEDS
        for key in (f"frozen_n200_noaug_s{seed}", f"layer4_n200_noaug_s{seed}")
    }


def select():
    data = load_split("val")
    assert len(data) == len(set(p for p, y in data)) == 304
    images = load_pixels(data)
    targets = torch.tensor([y for p, y in data])
    records = registry()
    scores = []
    for pct in GRID:
        values = []
        for seed in SEEDS:
            model = make_model(seed, pct, records)
            mode = "frozen" if pct == 100 else "layer4"
            features = cache(model, mode, images)
            pred = torch.cat(
                [
                    head(model, mode, features[ids]).argmax(1).cpu()
                    for ids in torch.arange(len(data)).split(32)
                ]
            )
            score = macro_f1(pred, targets)
            values.append(score)
            if pct in (0, 100):
                method = "layer4" if pct == 0 else "frozen"
                expected = records[f"{method}_n200_noaug_s{seed}"]["best_val"]
                if abs(score - expected) > 1e-7:
                    raise ValueError(
                        f"Validation endpoint mismatch: {pct}, {seed}, {score}, {expected}"
                    )
        scores.append(dict(frozen_pct=pct, seed_scores=values, mean=mean(values)))
    threshold = scores[0]["mean"] - 0.010
    chosen = max(r["frozen_pct"] for r in scores if r["mean"] >= threshold)
    lock = dict(
        frozen_pct=chosen,
        validation_n=len(data),
        tolerance=0.010,
        threshold=threshold,
        split_hash=file_sha(ROOT / "splits/split.csv"),
        endpoint_sha256=endpoint_hashes(records),
        seeds=SEEDS,
        validation_scores=scores,
        criteria={"RealWaste5": -0.010, "TACO4": 0.020, "TrashNet4": 0.0},
    )
    path = DEST / "selection.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(lock, indent=2))
    tmp.replace(path)
    print(json.dumps(lock), flush=True)


def evaluate():
    lock = json.loads((DEST / "selection.json").read_text())
    protocol = json.loads((OUT / "protocol.json").read_text())
    assert file_sha(OUT / "manifest.csv") == protocol["manifest_sha256"]
    assert file_sha(ROOT / "splits/split.csv") == lock["split_hash"]
    records = registry()
    if "endpoint_sha256" in lock:
        matches = endpoint_hashes(records) == lock["endpoint_sha256"]
    else:
        # Locks saved by earlier runs identify the complete registry file.
        matches = file_sha(OUT / "models.json") == lock["registry_hash"]
    if not matches:
        raise ValueError("The selection does not match this run. Run weight_mix.py select first.")
    models = [make_model(s, lock["frozen_pct"], records) for s in SEEDS]
    with (OUT / "manifest.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    transform = build_transform(False)

    def decode(row):
        im = load_image(row)
        if (
            hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
            != row["pixel_digest"]
        ):
            raise ValueError(f"Unexpected pixels for {row['sample_id']}")
        return transform(im)

    path = DEST / "predictions.csv"
    temp = path.with_suffix(".tmp")
    with ThreadPoolExecutor(max_workers=5) as pool, temp.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            ["seed", "frozen_pct", "domain", "sample_id", "source_id", "true", "pred"]
        )
        for start in range(0, len(rows), 32):
            batch = rows[start : start + 32]
            x = torch.stack(list(pool.map(decode, batch))).to(DEVICE)
            for seed, model in zip(SEEDS, models):
                pred = model(x).argmax(1).tolist()
                writer.writerows(
                    (
                        seed,
                        lock["frozen_pct"],
                        r["domain"],
                        r["sample_id"],
                        r["source_id"],
                        r["label"],
                        CLASSES[k],
                    )
                    for r, k in zip(batch, pred)
                )
            if start % 1024 == 0:
                print("Evaluated", start, "/", len(rows), flush=True)
    temp.replace(path)
    print(len(rows) * len(SEEDS), "predictions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("select", "evaluate"))
    stage = parser.parse_args().stage
    torch.set_num_threads(2)
    DEST.mkdir(exist_ok=True, parents=True)
    with torch.inference_mode():
        (select if stage == "select" else evaluate)()
