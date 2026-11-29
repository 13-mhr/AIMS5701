"""Independent final audit of predictions, metrics, provenance and report outputs."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean
import hashlib

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/cross"
LABELS = ["Food Organics", "Glass", "Metal", "Paper", "Plastic"]


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify():
    manifest = {r["sample_id"]: r for r in read("manifest.csv")}
    lock = json.loads((OUT / "protocol.json").read_text())
    assert (
        hashlib.sha256((OUT / "manifest.csv").read_bytes()).hexdigest()
        == lock["manifest_sha256"]
    )
    assert not set(lock["conflicting_external_ids"]) & set(manifest)
    models = json.loads((OUT / "models.json").read_text())
    assert len(models) == len({r["condition"] for r in models}) == 15
    for r in models:
        assert (
            hashlib.sha256((ROOT / r["path"]).read_bytes()).hexdigest() == r["sha256"]
        )
    dups = read("near_duplicates.csv")
    exclude = {
        r["second"]
        for r in dups
        if r["domain1"] == r["domain2"] == "RealWaste"
        and r["split1"] != "test"
        and r["split2"] == "test"
    }
    preds = read("predictions.csv")
    assert len(preds) == 15 * len(manifest)
    assert len({(r["condition"], r["sample_id"]) for r in preds}) == len(preds)
    counts = {}
    for r in preds:
        original = manifest[r["sample_id"]]
        assert all(
            original[k] == r[v]
            for k, v in [
                ("domain", "domain"),
                ("source_id", "source_id"),
                ("label", "true"),
            ]
        )
        assert r["pred"] in LABELS
        for scope in ("original5", "shared4", "original5_clean", "shared4_clean"):
            if r["domain"] != "RealWaste" and scope != "shared4":
                continue
            if scope.startswith("shared4") and r["true"] == LABELS[0]:
                continue
            if scope.endswith("_clean") and r["sample_id"] in exclude:
                continue
            counts.setdefault((r["condition"], r["domain"], scope), Counter())[
                r["true"], r["pred"]
            ] += 1
    scores = read("scores.csv")
    assert len(scores) == len(counts) == 90
    for r in scores:
        c = counts[r["condition"], r["domain"], r["scope"]]
        n = sum(c.values())
        assert int(r["n"]) == n
        assert abs(sum(c[l, l] for l in LABELS) / n - float(r["accuracy"])) < 1e-12
        f1 = []
        for l in (LABELS if r["scope"].startswith("original5") else LABELS[1:]):
            tp = c[l, l]
            actual = sum(c[l, p] for p in LABELS)
            predicted = sum(c[t, l] for t in LABELS)
            f1.append(2 * tp / (actual + predicted))
            assert abs(tp / actual - float(r["recall_" + l])) < 1e-12
        assert abs(float(r["macro_f1"]) - mean(f1)) < 1e-12
    for file in ("cross_scene.png", "material_recall.png", "external_cases.png"):
        with Image.open(OUT / "figures" / file) as im:
            im.verify()
    print(
        f"Verified {len(models)} checkpoints, {len(manifest)} unique samples, {len(preds)} predictions, {len(scores)} scorecards and 3 figures."
    )


if __name__ == "__main__":
    verify()
