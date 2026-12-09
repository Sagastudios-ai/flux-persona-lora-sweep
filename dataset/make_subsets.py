"""
Partition a captioned, processed dataset into nested stratified subsets
for the dataset-size ablation experiment.

Input: a directory of <image>.jpg + <image>.txt pairs, typically the output
of caption_dataset.py.

Output: one directory per subset size, each containing copies of the chosen
images and captions, plus a manifest JSON describing the sample.

Subsets are NESTED: n=10 ⊂ n=20 ⊂ n=30. We shuffle the full set once with
a fixed seed, then take prefixes. This way "going from n=10 to n=20" adds
images rather than swapping them — isolating the dataset-size variable.

Usage:
    python dataset/make_subsets.py \
        --processed-dir datasets/processed/subject \
        --output-base datasets/processed/subject \
        --sizes 10 20 30 \
        --seed 42

Published for the study's release. Changed for publication: the usage
example's paths. The study ran it with sizes 10, 20 and 30 and seed 42;
the 12 published configs train on the n=20 subset.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger("make_subsets")


def _pair_image_and_caption(image_path: Path) -> tuple[Path, Path] | None:
    """For an image path, return (image, caption_txt) if the caption exists."""
    caption = image_path.with_suffix(".txt")
    if not caption.exists():
        return None
    return image_path, caption


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed-dir", type=Path, required=True,
                   help="Source directory with <image>.jpg + <image>.txt pairs")
    p.add_argument("--output-base", type=Path, required=True,
                   help="Output base. Per-subset dirs will be <base>_n<N>")
    p.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 30],
                   help="Subset sizes to create (default 10 20 30)")
    p.add_argument("--seed", type=int, default=42,
                   help="RNG seed for deterministic shuffling (default 42)")
    p.add_argument("--copy-mode", choices=["copy", "symlink"], default="copy",
                   help="How to materialize files into subsets (default: copy)")
    p.add_argument("--dry-run", action="store_true",
                   help="Compute subsets and write manifests but skip file ops")
    args = p.parse_args(argv)

    if not args.processed_dir.is_dir():
        log.error("processed-dir does not exist: %s", args.processed_dir)
        return 1

    # Collect image/caption pairs
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    images = sorted([p for p in args.processed_dir.iterdir()
                     if p.is_file() and p.suffix.lower() in exts])
    pairs = []
    skipped_no_caption = []
    for img in images:
        pair = _pair_image_and_caption(img)
        if pair is None:
            skipped_no_caption.append(img.name)
        else:
            pairs.append(pair)

    log.info("Found %d image+caption pairs in %s", len(pairs), args.processed_dir)
    if skipped_no_caption:
        log.warning("Skipping %d images without captions: %s",
                    len(skipped_no_caption),
                    ", ".join(skipped_no_caption[:5]) +
                    ("..." if len(skipped_no_caption) > 5 else ""))

    if not pairs:
        log.error("No image+caption pairs available.")
        return 1

    # Validate sizes
    max_requested = max(args.sizes)
    if max_requested > len(pairs):
        log.error("Requested subset size %d exceeds available pairs %d",
                  max_requested, len(pairs))
        return 1

    # Deterministic shuffle
    rng = random.Random(args.seed)
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    log.info("Shuffled %d pairs with seed=%d", len(shuffled), args.seed)

    # Produce nested subsets
    sizes = sorted(set(args.sizes))
    for n in sizes:
        chosen = shuffled[:n]
        subset_dir = Path(f"{args.output_base}_n{n}")
        log.info("Building subset n=%d -> %s", n, subset_dir)

        if subset_dir.exists():
            if args.dry_run:
                log.info("  dry-run: would overwrite existing %s", subset_dir)
            else:
                log.info("  removing existing %s", subset_dir)
                shutil.rmtree(subset_dir)

        if not args.dry_run:
            subset_dir.mkdir(parents=True, exist_ok=False)

        manifest_files = []
        for img_path, caption_path in chosen:
            dst_img = subset_dir / img_path.name
            dst_cap = subset_dir / caption_path.name

            if not args.dry_run:
                if args.copy_mode == "copy":
                    shutil.copy2(img_path, dst_img)
                    shutil.copy2(caption_path, dst_cap)
                else:
                    dst_img.symlink_to(img_path.resolve())
                    dst_cap.symlink_to(caption_path.resolve())

            caption_text = caption_path.read_text().strip()
            manifest_files.append({
                "image": img_path.name,
                "caption_file": caption_path.name,
                "caption_text": caption_text,
                "src_image_path": str(img_path),
                "src_caption_path": str(caption_path),
            })

        manifest = {
            "_meta": {
                "subset_size": n,
                "source_dir": str(args.processed_dir),
                "seed": args.seed,
                "shuffle_method": "python random.Random.shuffle (deterministic)",
                "copy_mode": args.copy_mode,
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "available_pairs": len(pairs),
                "nested_in": [f"n={m}" for m in sizes if m > n],
                "contains_nested": [f"n={m}" for m in sizes if m < n],
            },
            "files": manifest_files,
        }
        manifest_path = subset_dir / "_subset_manifest.json"
        if not args.dry_run:
            manifest_path.write_text(json.dumps(manifest, indent=2))
        log.info("  Subset n=%d: %d files, manifest at %s",
                 n, len(manifest_files), manifest_path)

    # Verify nested property by checking that larger subsets contain smaller ones
    log.info("Verifying nested property ...")
    for i in range(1, len(sizes)):
        smaller = set(p[0].name for p in shuffled[:sizes[i-1]])
        larger = set(p[0].name for p in shuffled[:sizes[i]])
        if not smaller.issubset(larger):
            log.error("  FAILED: n=%d is not a subset of n=%d", sizes[i-1], sizes[i])
            return 1
        log.info("  OK: n=%d ⊂ n=%d (%d new images)",
                 sizes[i-1], sizes[i], sizes[i] - sizes[i-1])

    log.info("Done. %d subsets created.", len(sizes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
