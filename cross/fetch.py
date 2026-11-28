"""Fetch official sources into project-local caches; resume completed files on retry."""

import csv
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/cross_cache"
TACO_COMMIT = "70479ad9adc3da971a8ae75ac97eb1026910eec7"
TRASH_COMMIT = "6fa2b878c6c1b4304b91109070ce0edf9279bb31"
MAPPING = {
    "Glass": [6, 9, 23, 26],
    "Metal": [0, 8, 10, 12, 28, 50, 52],
    "Paper": [30, 31, 32, 33, 34],
    "Plastic": [4, 5, 7, 21, 24, 27, 29, 36, 39, 47, 49, 55],
}
BY_ID = {i: label for label, ids in MAPPING.items() for i in ids}


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(15, 75)) as response:
                response.raise_for_status()
                with tmp.open("wb") as out:
                    for chunk in response.iter_content(1024 * 256):
                        out.write(chunk)
                size = response.headers.get("Content-Length")
                if (
                    size
                    and not response.headers.get("Content-Encoding")
                    and tmp.stat().st_size != int(size)
                ):
                    raise IOError("incomplete download")
            tmp.replace(dest)
            return
        except (requests.RequestException, OSError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def realwaste():
    with (ROOT / "splits/split.csv").open() as f:
        targets = {Path(r["path"]).name: ROOT / r["path"] for r in csv.DictReader(f)}
    archive = CACHE / "realwaste.zip"
    download("https://archive.ics.uci.edu/static/public/908/realwaste.zip", archive)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            path = targets.get(Path(name).name)
            if path is not None and not path.exists():
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(z.read(name))
    missing = [p for p in targets.values() if not p.is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} RealWaste images: {missing[:2]}")
    print("RealWaste ready", len(targets), flush=True)


def trashnet():
    archive = CACHE / "trashnet.zip"
    download(
        f"https://raw.githubusercontent.com/garythung/trashnet/{TRASH_COMMIT}/data/dataset-resized.zip",
        archive,
    )
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            p = Path(name)
            if (
                p.suffix.lower() == ".jpg"
                and p.parent.name.title() in MAPPING
                and not p.name.startswith(".")
            ):
                dest = CACHE / "trashnet" / p.parent.name.title() / p.name
                dest.parent.mkdir(exist_ok=True, parents=True)
                if not dest.exists():
                    dest.write_bytes(z.read(name))
    print("TrashNet ready", flush=True)


def eligible(row):
    return (
        row["category_id"] in BY_ID
        and not row["iscrowd"]
        and min(row["bbox"][2:]) >= 32
    )


def require_taco_images(missing_ids):
    if missing_ids:
        ids = ", ".join(str(i) for i in sorted(missing_ids))
        raise RuntimeError(f"Missing required TACO image IDs: {ids}. Rerun python cross/fetch.py.")


def taco():
    ann = CACHE / "annotations.json"
    download(
        f"https://raw.githubusercontent.com/pedropro/TACO/{TACO_COMMIT}/data/annotations.json",
        ann,
    )
    doc = json.loads(ann.read_text(encoding="utf-8"))
    ids = {r["image_id"] for r in doc["annotations"] if eligible(r)}
    images = [im for im in doc["images"] if im["id"] in ids]

    def fetch(im):
        try:
            download(im["flickr_url"], CACHE / "taco" / im["file_name"])
            return None
        except (OSError, requests.RequestException) as exc:
            return {"image_id": im["id"], "reason": str(exc)}

    with ThreadPoolExecutor(max_workers=12) as pool:
        errors = []
        for i, error in enumerate(pool.map(fetch, images), 1):
            if error:
                errors.append(error)
            if i % 100 == 0:
                print("TACO", i, "/", len(images), flush=True)
    (CACHE / "download_failures.json").write_text(json.dumps(errors, indent=2))
    require_taco_images([error["image_id"] for error in errors])
    print("TACO finished", len(images), "failed", len(errors), flush=True)


def weights():
    dest = CACHE / "torch/hub/checkpoints/resnet18-f37072fd.pth"
    download("https://download.pytorch.org/models/resnet18-f37072fd.pth", dest)
    import hashlib

    if not hashlib.sha256(dest.read_bytes()).hexdigest().startswith("f37072fd"):
        raise ValueError("Pretrained weights checksum mismatch")


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(job) for job in (realwaste, trashnet, taco, weights)]
        for task in tasks:
            task.result()
