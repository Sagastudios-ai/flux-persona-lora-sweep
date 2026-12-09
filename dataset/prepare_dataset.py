"""
Prepare raw photos of one person into FLUX-LoRA-ready training crops.

Pipeline:
  1. Read each image from --raw-dir
  2. Detect faces (RetinaFace)
  3. Reject images with: no face, multiple equally-large faces, or face too small
  4. Crop to a square centered on the face with configurable padding ratio
  5. Resize to --target-size (default 1024)
  6. Perceptual-hash dedupe (drop near-duplicates)
  7. Save to --processed-dir with sequential names

Outputs a CSV manifest with per-image acceptance/rejection reasons.

Usage:
    python dataset/prepare_dataset.py \
        --raw-dir datasets/raw/subject \
        --processed-dir datasets/processed/subject

Published for the study's release. Changed for publication: this docstring
only. The code is the version that built the study's training crops, run
with the defaults below (1024 px, face padding 1.5, minimum face 200 px,
perceptual-hash distance 5).
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger("prepare_dataset")


@dataclass
class ProcessResult:
    src: str
    status: str
    out_name: str = ""
    face_w: int = 0
    face_h: int = 0
    out_size: int = 0
    phash: str = ""
    reason: str = ""


def _crop_square_around_face(img, face_box, pad):
    x1, y1, x2, y2 = face_box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    face_size = max(x2 - x1, y2 - y1)
    crop_size = face_size * pad
    half = crop_size / 2
    left = max(0, int(cx - half))
    top = max(0, int(cy - half))
    right = min(img.width, int(cx + half))
    bottom = min(img.height, int(cy + half))
    w = right - left
    h = bottom - top
    if w != h:
        side = min(w, h)
        cx2 = (left + right) / 2
        cy2 = (top + bottom) / 2
        left = max(0, int(cx2 - side / 2))
        top = max(0, int(cy2 - side / 2))
        right = left + side
        bottom = top + side
    return img.crop((left, top, right, bottom))


def _detect_faces(img):
    from retinaface import RetinaFace
    arr = np.array(img.convert("RGB"))
    raw = RetinaFace.detect_faces(arr)
    if not isinstance(raw, dict):
        return []
    faces = []
    for v in raw.values():
        if not isinstance(v, dict):
            continue
        x1, y1, x2, y2 = v["facial_area"]
        score = v.get("score", 0.0)
        faces.append({
            "box": (int(x1), int(y1), int(x2), int(y2)),
            "score": float(score),
            "area": (x2 - x1) * (y2 - y1),
        })
    faces.sort(key=lambda f: -f["area"])
    return faces


def _is_ambiguous_multiface(faces, dominance_ratio=0.6):
    if len(faces) < 2:
        return False
    a1 = faces[0]["area"]
    a2 = faces[1]["area"]
    return a1 < dominance_ratio * (a1 + a2)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--processed-dir", type=Path, required=True)
    p.add_argument("--target-size", type=int, default=1024)
    p.add_argument("--face-pad", type=float, default=1.5)
    p.add_argument("--min-face-pixels", type=int, default=200)
    p.add_argument("--phash-threshold", type=int, default=5)
    p.add_argument("--name-prefix", default="img")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    if not args.raw_dir.is_dir():
        log.error("raw-dir does not exist: %s", args.raw_dir)
        return 1

    try:
        import imagehash
    except ImportError:
        log.error("imagehash not installed. pip install imagehash")
        return 1
    try:
        from retinaface import RetinaFace  # noqa: F401
    except ImportError:
        log.error("retina-face not installed. pip install retina-face")
        return 1

    args.processed_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".webp"}
    srcs = sorted([p for p in args.raw_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in exts])
    log.info("Found %d input images", len(srcs))

    results = []
    seen_hashes = []
    out_idx = 0

    for src in srcs:
        rel = src.name
        try:
            img = Image.open(src).convert("RGB")
        except Exception as e:
            log.warning("  %s: open failed: %s", rel, e)
            results.append(ProcessResult(src=rel, status="error", reason=str(e)[:200]))
            continue

        faces = _detect_faces(img)
        if not faces:
            log.info("  %s: no face detected", rel)
            results.append(ProcessResult(src=rel, status="no_face"))
            continue

        if _is_ambiguous_multiface(faces):
            n = len(faces)
            log.info("  %s: %d faces, no clear dominant", rel, n)
            results.append(ProcessResult(src=rel, status="ambiguous_face",
                                         reason=f"{n} faces; a1={faces[0]['area']} a2={faces[1]['area']}"))
            continue

        face = faces[0]
        fx1, fy1, fx2, fy2 = face["box"]
        face_w = fx2 - fx1
        face_h = fy2 - fy1
        if max(face_w, face_h) < args.min_face_pixels:
            log.info("  %s: face too small (%dx%d)", rel, face_w, face_h)
            results.append(ProcessResult(src=rel, status="tiny_face",
                                         face_w=face_w, face_h=face_h))
            continue

        crop = _crop_square_around_face(img, face["box"], args.face_pad)
        crop = crop.resize((args.target_size, args.target_size), Image.LANCZOS)

        phash = imagehash.phash(crop, hash_size=8)
        dup_of = None
        for prev_hash, prev_name in seen_hashes:
            if phash - prev_hash <= args.phash_threshold:
                dup_of = prev_name
                break
        if dup_of is not None:
            log.info("  %s: duplicate of %s (dist<=%d)", rel, dup_of, args.phash_threshold)
            results.append(ProcessResult(src=rel, status="dedupe",
                                         face_w=face_w, face_h=face_h,
                                         phash=str(phash), reason=f"dup_of={dup_of}"))
            continue

        out_idx += 1
        out_name = f"{args.name_prefix}_{out_idx:03d}.jpg"
        out_path = args.processed_dir / out_name
        if not args.dry_run:
            crop.save(out_path, quality=95)
        seen_hashes.append((phash, out_name))
        log.info("  %s -> %s (face %dx%d)", rel, out_name, face_w, face_h)
        results.append(ProcessResult(src=rel, status="ok", out_name=out_name,
                                     face_w=face_w, face_h=face_h,
                                     out_size=args.target_size, phash=str(phash)))

    manifest_path = args.processed_dir / "_prep_manifest.csv"
    with manifest_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["src", "status", "out_name", "face_w",
                                          "face_h", "out_size", "phash", "reason"])
        w.writeheader()
        for r in results:
            w.writerow(r.__dict__)

    counts = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    log.info("Summary: %s", counts)
    log.info("Accepted %d images -> %s", counts.get("ok", 0), args.processed_dir)
    log.info("Manifest: %s", manifest_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
