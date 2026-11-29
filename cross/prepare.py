"""Audit image identity and freeze all evaluation inputs before prediction."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict

from concurrent.futures import ThreadPoolExecutor
from scipy.fft import dctn
import numpy as np
from PIL import Image
from images import load_image

from fetch import (
    BY_ID, CACHE, ROOT, TACO_COMMIT, TRASH_COMMIT, eligible, require_taco_images,
)

OUT = ROOT / "results/cross"
FIELDS = [
    "domain",
    "split",
    "sample_id",
    "source_id",
    "label",
    "path",
    "box",
    "width",
    "height",
    "pixel_digest",
]
MAT = ["Glass", "Metal", "Paper", "Plastic"]


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def record(domain, split, sid, source, label, path, box="", width="", height=""):
    return dict(
        zip(FIELDS[:-1], [domain, split, sid, source, label, path, box, width, height])
    )


def collect():
    with (ROOT / "splits/split.csv").open() as f:
        rows = [
            record("RealWaste", r["split"], r["path"], r["path"], r["label"], r["path"])
            for r in csv.DictReader(f)
        ]
    rows.sort(key=lambda r: (["train", "val", "test"].index(r["split"]), r["path"]))
    trash = sorted((CACHE / "trashnet").glob("*/*.jpg"))
    assert len(trash) == 1987
    rows.extend(
        record(
            "TrashNet",
            "test",
            "trash/" + p.name,
            p.name,
            p.parent.name,
            p.relative_to(ROOT).as_posix(),
        )
        for p in trash
    )
    annotations = json.loads((CACHE / "annotations.json").read_text())
    images = {r["id"]: r for r in annotations["images"]}
    errors = json.loads((CACHE / "download_failures.json").read_text())
    required_ids = {a["image_id"] for a in annotations["annotations"] if eligible(a)}
    missing_files = {
        i for i in required_ids if not (CACHE / "taco" / images[i]["file_name"]).is_file()
    }
    require_taco_images(missing_files | {int(e["image_id"]) for e in errors})
    candidates = Counter()
    for ann in sorted(annotations["annotations"], key=lambda r: r["id"]):
        if not eligible(ann):
            continue
        label = BY_ID[ann["category_id"]]
        candidates[label] += 1
        im = images[ann["image_id"]]
        p = CACHE / "taco" / im["file_name"]
        x, y, w, h = ann["bbox"]
        bounds = [
            max(0, math.floor(x)),
            max(0, math.floor(y)),
            min(im["width"], math.ceil(x + w)),
            min(im["height"], math.ceil(y + h)),
        ]
        if min(bounds[2] - bounds[0], bounds[3] - bounds[1]) < 32:
            continue
        rows.append(
            record(
                "TACO",
                "test",
                "taco/" + str(ann["id"]),
                str(im["id"]),
                label,
                p.relative_to(ROOT).as_posix(),
                ",".join(map(str, bounds)),
                im["width"],
                im["height"],
            )
        )
    assert candidates == {"Glass": 204, "Metal": 487, "Paper": 173, "Plastic": 1805}
    return rows, dict(candidates)


def audit():
    rows, candidates = collect()
    # Five disjoint bit blocks guarantee a shared block at Hamming distance <=4.
    indexes = [defaultdict(list) for _ in range(5)]
    seen = []
    pairs = []
    keep = []
    conflicts = set()

    def signature(row):
        im = load_image(row)
        pixel = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
        small = im.resize((32, 32), Image.Resampling.BILINEAR)
        thumb = np.asarray(small, dtype=np.int16)
        gray = np.asarray(small.convert("L"), dtype=np.float32)
        coeff = dctn(gray, type=2, norm="ortho")[:8, :8].ravel()
        bits = int.from_bytes(
            np.packbits(coeff > np.median(coeff[1:])).tobytes(), "big"
        )
        return pixel, thumb, bits

    with ThreadPoolExecutor(max_workers=5) as pool:
        signatures = list(pool.map(signature, rows))
    for row, (pixel, thumb, bits) in zip(rows, signatures):
        row["pixel_digest"] = pixel
        keys = [(bits >> (13 * i)) & 8191 for i in range(5)]
        nearby = sorted({j for i, k in enumerate(keys) for j in indexes[i][k]})
        exclude = False
        for j in nearby:
            ref, other, other_thumb = seen[j]
            dist = bin(bits ^ other).count("1")
            if dist > 4:
                continue
            mad = float(np.abs(thumb - other_thumb).mean())
            if pixel != ref["pixel_digest"] and mad > 8:
                continue
            pairs.append(
                dict(
                    first=ref["sample_id"],
                    second=row["sample_id"],
                    domain1=ref["domain"],
                    domain2=row["domain"],
                    split1=ref["split"],
                    split2=row["split"],
                    hamming=dist,
                    rgb_mad=round(mad, 3),
                    same_pixels=pixel == ref["pixel_digest"],
                )
            )
            if row["domain"] != "RealWaste":
                exclude = True
                if (
                    pixel == ref["pixel_digest"]
                    and ref["label"] != row["label"]
                    and ref["domain"] != "RealWaste"
                ):
                    conflicts.update([row["sample_id"], ref["sample_id"]])
        if not exclude:
            for i, k in enumerate(keys):
                indexes[i][k].append(len(seen))
            seen.append((row, bits, thumb))
            if row["split"] == "test":
                keep.append(row)
    keep = [r for r in keep if r["sample_id"] not in conflicts]
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "manifest.csv"
    write_csv(manifest, keep, FIELDS)
    write_csv(
        OUT / "near_duplicates.csv",
        pairs,
        [
            "first",
            "second",
            "domain1",
            "domain2",
            "split1",
            "split2",
            "hamming",
            "rgb_mad",
            "same_pixels",
        ],
    )
    counts = Counter((r["domain"], r["label"]) for r in keep)
    if any(counts[d, l] == 0 for d in ("RealWaste", "TrashNet", "TACO") for l in MAT):
        raise ValueError("Missing evaluation class")
    lock = dict(
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        input_split_sha256=hashlib.sha256(
            (ROOT / "splits/split.csv").read_bytes()
        ).hexdigest(),
        subsets_sha256=hashlib.sha256(
            (ROOT / "splits/subsets.json").read_bytes()
        ).hexdigest(),
        mapping=BY_ID,
        taco_commit=TACO_COMMIT,
        trash_commit=TRASH_COMMIT,
        candidates=candidates,
        download_missing_instances={},
        counts={
            d: {l: n for (dd, l), n in counts.items() if dd == d}
            for d in sorted({d for d, l in counts})
        },
        conflicting_external_ids=sorted(conflicts),
        duplicate_pairs=len(pairs),
        source_cross_split_pairs=sum(
            p["domain2"] == "RealWaste" and p["split1"] != p["split2"] for p in pairs
        ),
        near_duplicate_rule="pHash64 Hamming <=4 and 32x32 RGB mean absolute difference <=8; exact pixels also match",
        configs=[
            "frozen/10/noaug",
            "frozen/200/noaug",
            "frozen/200/aug",
            "layer4/200/noaug",
            "layer4/200/aug",
        ],
        seeds=[0, 1, 2],
        case_comparison="seed 0, n=200, no augmentation; fixed sample seed 5701",
    )
    (OUT / "protocol.json").write_text(json.dumps(lock, indent=2))
    print(
        json.dumps(lock["counts"]),
        "pairs",
        len(pairs),
        "source split pairs",
        lock["source_cross_split_pairs"],
    )


if __name__ == "__main__":
    audit()
