"""
CLIP image-prompt alignment scorer.

Loads OpenCLIP ViT-L/14 once, scores a directory of (image, prompt) pairs,
writes CSV with cosine similarity in CLIPScore convention (0-100 scale).

Usage:
    python clip_score.py \
        --image-dir /path/to/generated/images \
        --manifest /path/to/manifest.json \
        --out /path/to/clip_scores.csv

The manifest is JSON:
    [
      {"image": "run_a_id_01_seed42.png", "prompt": "a photo of jane smith"},
      ...
    ]

Or to score one (image, prompt) pair from the CLI:
    python clip_score.py --image foo.png --prompt "a photo of a corgi"
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from PIL import Image

# Import OpenCLIP lazily so --help works without the import cost
def _load_open_clip():
    import open_clip
    return open_clip


logging.basicConfig(
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger("clip_score")


# CLIPScore convention: w=2.5, clamped to [0, 1] before scaling.
# See Hessel et al. 2021 "CLIPScore: A Reference-free Evaluation Metric for Image Captioning".
# We expose both raw cosine and CLIPScore so downstream code can pick.
CLIPSCORE_W = 2.5
DEFAULT_MODEL = "ViT-L-14"
DEFAULT_PRETRAINED = "openai"


@dataclass
class ScoringConfig:
    model_name: str = DEFAULT_MODEL
    pretrained: str = DEFAULT_PRETRAINED
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size: int = 16


class CLIPScorer:
    def __init__(self, cfg: ScoringConfig = ScoringConfig()):
        self.cfg = cfg
        open_clip = _load_open_clip()

        log.info(
            "Loading %s/%s on %s ...", cfg.model_name, cfg.pretrained, cfg.device
        )
        model, _, preprocess = open_clip.create_model_and_transforms(
            cfg.model_name, pretrained=cfg.pretrained, device=cfg.device
        )
        model.eval()
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(cfg.model_name)
        log.info("Model loaded.")

    @torch.no_grad()
    def score_batch(self, images: list[Image.Image], prompts: list[str]) -> list[dict]:
        """Score a batch of (image, prompt) pairs. Returns list of result dicts."""
        if len(images) != len(prompts):
            raise ValueError(
                f"images ({len(images)}) and prompts ({len(prompts)}) must match"
            )

        img_tensors = torch.stack(
            [self.preprocess(img) for img in images]
        ).to(self.cfg.device)
        text_tokens = self.tokenizer(prompts).to(self.cfg.device)

        img_feats = self.model.encode_image(img_tensors)
        txt_feats = self.model.encode_text(text_tokens)

        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
        txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True)

        # Per-pair cosine, not the full similarity matrix
        cos = (img_feats * txt_feats).sum(dim=-1)
        clipscore = (CLIPSCORE_W * cos.clamp(min=0)).clamp(max=1.0) * 100.0

        return [
            {"cosine": float(c.item()), "clipscore": float(s.item())}
            for c, s in zip(cos, clipscore)
        ]

    def score_pairs(
        self, pairs: list[tuple[Path, str]]
    ) -> Iterable[dict]:
        """Score (image_path, prompt) pairs in batches. Yields result dicts."""
        bs = self.cfg.batch_size
        for i in range(0, len(pairs), bs):
            chunk = pairs[i : i + bs]
            images = [Image.open(p).convert("RGB") for p, _ in chunk]
            prompts = [t for _, t in chunk]
            results = self.score_batch(images, prompts)
            for (path, prompt), result in zip(chunk, results):
                yield {
                    "image": str(path),
                    "prompt": prompt,
                    "cosine": result["cosine"],
                    "clipscore": result["clipscore"],
                }


def _load_manifest(manifest_path: Path, image_dir: Path) -> list[tuple[Path, str]]:
    with manifest_path.open() as f:
        manifest = json.load(f)
    pairs: list[tuple[Path, str]] = []
    for entry in manifest:
        img_path = image_dir / entry["image"]
        if not img_path.exists():
            log.warning("Missing image, skipping: %s", img_path)
            continue
        pairs.append((img_path, entry["prompt"]))
    return pairs


def _write_csv(out_path: Path, rows: Iterable[dict]) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", newline="") as f:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                writer.writeheader()
            writer.writerow(row)
            n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image-dir", type=Path, help="Directory containing generated images")
    p.add_argument("--manifest", type=Path, help="JSON manifest of {image, prompt} entries")
    p.add_argument("--out", type=Path, help="Output CSV path")
    p.add_argument("--image", type=Path, help="Score a single image (alt to --image-dir/--manifest)")
    p.add_argument("--prompt", type=str, help="Prompt for --image mode")
    p.add_argument("--device", default=None, help="Override device (cuda|cpu)")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args(argv)

    cfg = ScoringConfig(
        device=args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
        batch_size=args.batch_size,
    )
    scorer = CLIPScorer(cfg)

    # Single-pair mode
    if args.image and args.prompt:
        img = Image.open(args.image).convert("RGB")
        result = scorer.score_batch([img], [args.prompt])[0]
        print(json.dumps({"image": str(args.image), "prompt": args.prompt, **result}, indent=2))
        return 0

    # Batch mode
    if not (args.image_dir and args.manifest and args.out):
        p.error("Use either --image+--prompt for one pair, or --image-dir+--manifest+--out for batch.")

    pairs = _load_manifest(args.manifest, args.image_dir)
    if not pairs:
        log.error("No valid (image, prompt) pairs found.")
        return 1
    log.info("Scoring %d pairs in batches of %d ...", len(pairs), cfg.batch_size)

    n = _write_csv(args.out, scorer.score_pairs(pairs))
    log.info("Wrote %d rows to %s", n, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
