"""
Aggregate scorer: combines CLIP and face-similarity across a generation directory.

Walks a directory of images named <run_id>__<prompt_id>__seed<N>.png,
joins each image with the prompt text from eval_prompts.json (substituting
[trigger] and optionally [PRODUCT]), runs both scorers, and writes:

  1. A per-image CSV with every score
  2. A per-bucket summary CSV (mean CLIP, mean face, composite score)
  3. A run-level summary CSV (one row per run_id with bucket means)

Usage:
    python aggregate.py \
        --image-dir outputs/generated/sweep_001 \
        --prompts eval/prompts/eval_prompts.json \
        --reference datasets/processed/j4ne/000.png \
        --trigger j4ne_smith \
        --product "perfume bottle" \
        --out-dir eval/results/sweep_001
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

# Local imports — these are siblings under eval/scoring/
sys.path.insert(0, str(Path(__file__).parent))
from clip_score import CLIPScorer, ScoringConfig as CLIPConfig
from face_similarity import FaceSimilarityScorer, ReferenceImageError

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger("aggregate")


# Filename pattern: <run_id>__<prompt_id>__seed<N>.<ext>
FILENAME_RE = re.compile(
    r"^(?P<run_id>.+?)__(?P<prompt_id>[a-z]+_\d+)__seed(?P<seed>\d+)\.(png|jpg|jpeg|webp)$",
    re.IGNORECASE,
)


@dataclass
class ScoreRow:
    run_id: str
    prompt_id: str
    bucket: str
    seed: int
    prompt: str               # final prompt with substitutions applied
    image: str
    clip_cosine: float
    clip_score: float
    face_similarity: float
    face_detected: bool
    face_confidence: float
    n_faces: int
    composite: float          # weighted CLIP+face per bucket weights
    error: str
    face_per_reference: str = ""   # JSON {reference_name: similarity}
    n_references: int = 1          # references contributing to face_similarity
    face_sim_max: float = 0.0      # robustness alternatives to the mean primary
    face_sim_trimmed: float = 0.0
    face_sim_spread: float = 0.0   # per-image reference disagreement
    # Detected face area as a fraction of the frame. Rekognition scores a face
    # crop, so a closer composition gives it more to work with: without this,
    # a similarity difference between configurations cannot be separated from
    # a framing difference.
    face_box_area: float = 0.0


def _parse_filename(name: str) -> dict | None:
    m = FILENAME_RE.match(name)
    if not m:
        return None
    d = m.groupdict()
    d["seed"] = int(d["seed"])
    return d


def _substitute(prompt: str, trigger: str, product: str | None) -> str:
    """Replace [trigger] and [PRODUCT] placeholders."""
    out = prompt.replace("[trigger]", trigger)
    if product:
        out = out.replace("[PRODUCT]", product)
    elif "[PRODUCT]" in out:
        # Product prompt but no product given; replace with generic so CLIP still scores
        out = out.replace("[PRODUCT]", "product")
    return out


def _load_prompts(path: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    """Return (prompts_by_id, bucket_weights)."""
    with path.open() as f:
        data = json.load(f)
    prompts = {p["id"]: p for p in data["prompts"]}
    weights = data.get("_meta", {}).get("scoring", {})
    return prompts, weights


def _composite(clip_score: float, face_similarity: float, weights: dict) -> float:
    """Weighted average of CLIPScore (0-100) and face similarity (0-100)."""
    w_face = weights.get("face_weight", 0.5)
    w_clip = weights.get("clip_weight", 0.5)
    return w_face * face_similarity + w_clip * clip_score


def _gather_pairs(
    image_dir: Path,
    prompts_by_id: dict[str, dict],
    trigger: str,
    product: str | None,
) -> list[dict]:
    """Walk image_dir, parse filenames, join with prompts. Returns list of work items."""
    items = []
    for path in sorted(image_dir.iterdir()):
        if not path.is_file():
            continue
        parsed = _parse_filename(path.name)
        if not parsed:
            log.warning("Skipping unparseable filename: %s", path.name)
            continue
        prompt_id = parsed["prompt_id"]
        if prompt_id not in prompts_by_id:
            log.warning("Skipping unknown prompt_id %s in %s", prompt_id, path.name)
            continue
        prompt = prompts_by_id[prompt_id]
        final_prompt = _substitute(prompt["text"], trigger, product)
        items.append({
            "path": path,
            "run_id": parsed["run_id"],
            "prompt_id": prompt_id,
            "seed": parsed["seed"],
            "bucket": prompt["bucket"],
            "prompt": final_prompt,
        })
    return items


def score_all(
    image_dir: Path,
    prompts_path: Path,
    references: list[Path],
    trigger: str,
    product: str | None,
) -> tuple[list[ScoreRow], dict]:
    prompts_by_id, bucket_weights = _load_prompts(prompts_path)
    items = _gather_pairs(image_dir, prompts_by_id, trigger, product)
    if not items:
        raise RuntimeError(f"No scoreable images found in {image_dir}")
    log.info("Scoring %d images", len(items))

    # Load CLIP once
    clip = CLIPScorer(CLIPConfig())

    # Set up face scorer with the held-out reference set.
    # Multiple references reduce the influence of any single reference's pose,
    # expression or lighting; see analysis/project_report.md (Axis6-EvalRef).
    face = FaceSimilarityScorer()
    face.set_references(references)

    # Score CLIP in batches
    pairs = [(it["path"], it["prompt"]) for it in items]
    clip_results = list(clip.score_pairs(pairs))
    clip_by_path = {r["image"]: r for r in clip_results}

    # Score faces one-by-one (Rekognition is API-bound, not GPU-bound)
    rows: list[ScoreRow] = []
    for it in items:
        c = clip_by_path.get(str(it["path"]), {})
        f = face.score_one(it["path"])

        weights = bucket_weights.get(it["bucket"], {"face_weight": 0.5, "clip_weight": 0.5})
        clip_score_val = c.get("clipscore", 0.0)
        composite = _composite(clip_score_val, f.similarity, weights)

        rows.append(ScoreRow(
            run_id=it["run_id"],
            prompt_id=it["prompt_id"],
            bucket=it["bucket"],
            seed=it["seed"],
            prompt=it["prompt"],
            image=str(it["path"]),
            clip_cosine=c.get("cosine", 0.0),
            clip_score=clip_score_val,
            face_similarity=f.similarity,
            face_detected=f.face_detected_in_target,
            face_confidence=f.target_face_confidence,
            n_faces=f.n_faces_in_target,
            face_per_reference=f.per_reference,
            n_references=f.n_references,
            face_sim_max=f.similarity_max,
            face_sim_trimmed=f.similarity_trimmed,
            face_sim_spread=f.similarity_spread,
            face_box_area=f.face_box_area,
            composite=composite,
            error=f.error,
        ))

    # Build per-bucket summary
    bucket_data: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        bucket_data[r.bucket]["clip"].append(r.clip_score)
        bucket_data[r.bucket]["cosine"].append(r.clip_cosine)
        bucket_data[r.bucket]["face"].append(r.face_similarity)
        bucket_data[r.bucket]["face_max"].append(r.face_sim_max)
        bucket_data[r.bucket]["face_trimmed"].append(r.face_sim_trimmed)
        bucket_data[r.bucket]["face_spread"].append(r.face_sim_spread)
        bucket_data[r.bucket]["face_box_area"].append(r.face_box_area)
        bucket_data[r.bucket]["composite"].append(r.composite)
        bucket_data[r.bucket]["face_detected_rate"].append(1.0 if r.face_detected else 0.0)

    bucket_summary = {
        bucket: {
            "n_images": len(data["clip"]),
            # Cosine is the prompt-adherence axis used in analysis; mean_clip
            # is the same quantity on the x250 CLIPScore rescale, retained for
            # continuity. 6dp because the differences that matter here live in
            # the fourth decimal - 2dp would collapse the observed range.
            "mean_cosine": round(mean(data["cosine"]), 6) if data["cosine"] else 0.0,
            "mean_clip": round(mean(data["clip"]), 2) if data["clip"] else 0.0,
            "mean_face": round(mean(data["face"]), 2) if data["face"] else 0.0,
            "mean_face_max": round(mean(data["face_max"]), 2) if data["face_max"] else 0.0,
            "mean_face_trimmed": round(mean(data["face_trimmed"]), 2) if data["face_trimmed"] else 0.0,
            "mean_face_spread": round(mean(data["face_spread"]), 2) if data["face_spread"] else 0.0,
            "mean_face_box_area": round(mean(data["face_box_area"]), 5) if data["face_box_area"] else 0.0,
            "mean_composite": round(mean(data["composite"]), 2) if data["composite"] else 0.0,
            "face_detected_rate": round(mean(data["face_detected_rate"]), 3) if data["face_detected_rate"] else 0.0,
        }
        for bucket, data in bucket_data.items()
    }

    return rows, bucket_summary


def _write_per_image_csv(out_path: Path, rows: list[ScoreRow]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))


def _write_bucket_summary_csv(out_path: Path, summary: dict, run_ids: set[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["bucket", "n_images", "mean_cosine", "mean_clip", "mean_face",
              "mean_composite", "face_detected_rate", "mean_face_max",
              "mean_face_trimmed", "mean_face_spread", "mean_face_box_area"]
    with out_path.open("w", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for bucket, stats in sorted(summary.items()):
            row = {"bucket": bucket, **stats}
            w.writerow(row)


def _write_run_summary_csv(out_path: Path, rows: list[ScoreRow]) -> None:
    """One row per run_id with per-bucket mean composite."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    by_run: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_run[r.run_id][r.bucket].append(r.composite)
    buckets_seen = sorted({r.bucket for r in rows})
    fields = ["run_id"] + [f"{b}_composite" for b in buckets_seen] + ["overall_composite", "n_images"]
    with out_path.open("w", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for run_id, bucket_scores in sorted(by_run.items()):
            row = {"run_id": run_id, "n_images": sum(len(v) for v in bucket_scores.values())}
            all_scores: list[float] = []
            for b in buckets_seen:
                vals = bucket_scores.get(b, [])
                row[f"{b}_composite"] = round(mean(vals), 2) if vals else ""
                all_scores.extend(vals)
            row["overall_composite"] = round(mean(all_scores), 2) if all_scores else ""
            w.writerow(row)


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _resolve_references(args) -> list[Path]:
    """Turn --reference / --reference-dir into a concrete list of paths."""
    if args.reference and args.reference_dir:
        raise SystemExit("Pass --reference or --reference-dir, not both")
    if args.reference_dir:
        if not args.reference_dir.is_dir():
            raise SystemExit(f"--reference-dir not a directory: {args.reference_dir}")
        refs = sorted(p for p in args.reference_dir.iterdir()
                      if p.suffix.lower() in IMAGE_EXTS)
        if not refs:
            raise SystemExit(f"No images found in {args.reference_dir}")
        return refs
    if args.reference:
        return list(args.reference)
    raise SystemExit("One of --reference or --reference-dir is required")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image-dir", type=Path, required=True)
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--reference", type=Path, action="append", default=None,
                   help="Reference image for face similarity. Repeatable. "
                        "Mutually exclusive with --reference-dir.")
    p.add_argument("--reference-dir", type=Path, default=None,
                   help="Directory of reference images; all image files in it "
                        "are used. Mutually exclusive with --reference.")

    p.add_argument("--trigger", type=str, required=True, help="Subject trigger token replacing [trigger]")
    p.add_argument("--product", type=str, default=None, help="Product noun replacing [PRODUCT] (optional)")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args(argv)

    try:
        references = _resolve_references(args)
        rows, bucket_summary = score_all(
            args.image_dir, args.prompts, references, args.trigger, args.product
        )
    except ReferenceImageError as e:
        log.error("Reference invalid: %s", e)
        return 2

    per_image = args.out_dir / "per_image_scores.csv"
    bucket = args.out_dir / "bucket_summary.csv"
    run = args.out_dir / "run_summary.csv"

    _write_per_image_csv(per_image, rows)
    _write_bucket_summary_csv(bucket, bucket_summary, {r.run_id for r in rows})
    _write_run_summary_csv(run, rows)

    log.info("Wrote %d per-image scores -> %s", len(rows), per_image)
    log.info("Wrote bucket summary       -> %s", bucket)
    log.info("Wrote run summary          -> %s", run)
    log.info("Bucket summary:")
    for b, s in sorted(bucket_summary.items()):
        log.info("  %-22s n=%-3d clip=%-6.2f face=%-6.2f composite=%-6.2f face_rate=%.2f",
                 b, s["n_images"], s["mean_clip"], s["mean_face"],
                 s["mean_composite"], s["face_detected_rate"])

    return 0


if __name__ == "__main__":
    sys.exit(main())
