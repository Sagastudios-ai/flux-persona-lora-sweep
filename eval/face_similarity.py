"""
AWS Rekognition face-similarity scorer.

Compares each generated image against a reference image (typically a training-set
photo of the subject). Returns similarity 0-100 plus detection diagnostics.

Usage:
    # Single pair
    python face_similarity.py \
        --reference /path/to/ref.png \
        --target /path/to/generated.png

    # Batch: one reference against many generated images
    python face_similarity.py \
        --reference /path/to/ref.png \
        --image-dir /path/to/generated/ \
        --out /path/to/face_scores.csv

CSV columns: image, similarity, face_detected_in_target,
             target_face_confidence, n_faces_in_target, error
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import boto3
from botocore.exceptions import ClientError

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger("face_similarity")


# Rekognition CompareFaces only returns matches above this threshold.
# Set low so we capture weak matches too (we want to know "different person, sim=20"
# not just "no match"). The Rekognition default is 80 which would hide most generation
# failure modes from us.
MIN_SIMILARITY_THRESHOLD = 0.0

# CompareFaces also has a face-quality filter. None means "no quality filter applied."
# "LOW" / "MEDIUM" / "HIGH" / "AUTO" / "NONE" are valid values; we use "NONE" so we
# see scores even for low-quality generated faces (which is the data we want to capture).
QUALITY_FILTER = "NONE"

# Retry settings for throttling / transient errors
MAX_RETRIES = 5
INITIAL_BACKOFF_SEC = 1.0


class ReferenceImageError(ValueError):
    """Raised when the reference image has no detectable face."""


@dataclass
class FaceScore:
    image: str
    similarity: float          # 0-100, aggregate across references; 0 if no match
    face_detected_in_target: bool
    target_face_confidence: float  # Rekognition's confidence the detected region IS a face
    n_faces_in_target: int     # 0 if none, 1+ if any detected
    error: str = ""            # populated when something went wrong; empty otherwise
    per_reference: str = ""    # JSON {reference_name: similarity}, one entry per reference
    n_references: int = 1      # how many references contributed to `similarity`
    # Alternative aggregations over the same per-reference values. `similarity`
    # (the mean) is the designated primary metric, following standard
    # template-based evaluation protocol (score-level mean fusion, IJB-A).
    # These are reported for robustness, not selection.
    similarity_max: float = 0.0
    similarity_trimmed: float = 0.0   # mean excluding one min and one max (needs >=3 refs)
    similarity_spread: float = 0.0    # max - min; per-image reference disagreement
    # Area of the detected face in the *generated* image, as a fraction of the
    # frame. Same regardless of which reference matched, so captured once.
    # Rekognition scores a face crop, so a composition that frames the subject
    # closer gives the scorer more to work with: without this, a similarity
    # difference between two configurations cannot be separated from a framing
    # difference. See project_report.md, Axis5-TSSampling.
    face_box_area: float = 0.0


def _read_bytes(path: Path) -> bytes:
    with path.open("rb") as f:
        return f.read()


def _call_with_retry(fn, *args, **kwargs):
    """Call a Rekognition fn with exponential backoff on throttling/transient errors."""
    backoff = INITIAL_BACKOFF_SEC
    last_exc = None
    for attempt in range(MAX_RETRIES):
        try:
            return fn(*args, **kwargs)
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            if code in {"ProvisionedThroughputExceededException", "ThrottlingException", "InternalServerError"}:
                last_exc = e
                log.warning("Rekognition transient error %s, retry %d/%d in %.1fs",
                            code, attempt + 1, MAX_RETRIES, backoff)
                time.sleep(backoff)
                backoff *= 2
                continue
            raise
    raise last_exc


class FaceSimilarityScorer:
    def __init__(self, region: str = "us-east-1"):
        self.client = boto3.client("rekognition", region_name=region)
        # list of (display_name, image_bytes)
        self._references: list[tuple[str, bytes]] = []

    def set_reference(self, path: Path) -> None:
        """Single-reference convenience wrapper. Kept for backwards compatibility."""
        self.set_references([path])

    def set_references(self, paths: list[Path]) -> None:
        """Load and validate reference images. Raises ReferenceImageError if any
        has no detectable face.

        Scoring a target against several references and aggregating reduces the
        influence of any one reference's pose, expression or lighting. See
        analysis/project_report.md (Axis6-EvalRef) for why this replaced
        single-reference scoring."""
        if not paths:
            raise ValueError("set_references() requires at least one path")
        refs: list[tuple[str, bytes]] = []
        for path in paths:
            data = _read_bytes(path)
            resp = _call_with_retry(self.client.detect_faces,
                                    Image={"Bytes": data}, Attributes=["DEFAULT"])
            faces = resp.get("FaceDetails", [])
            if not faces:
                raise ReferenceImageError(f"No face detected in reference {path}")
            if len(faces) > 1:
                log.warning("Reference %s has %d faces; Rekognition will use the "
                            "largest for comparison.", path, len(faces))
            refs.append((path.name, data))
        self._references = refs
        log.info("References set: %d image(s) [%s]",
                 len(refs), ", ".join(n for n, _ in refs))

    def set_reference_bytes(self, name: str, data: bytes) -> None:
        """Set a single in-memory reference. Used by callers that hold bytes
        rather than paths and have already validated them."""
        self._references = [(name, data)]

    @staticmethod
    def _stats(values: list[float]) -> dict:
        """Mean (primary), max, trimmed mean, and spread over per-reference scores."""
        if not values:
            return {"mean": 0.0, "max": 0.0, "trimmed": 0.0, "spread": 0.0}
        mean = sum(values) / len(values)
        vmax = max(values)
        if len(values) >= 3:
            t = sorted(values)[1:-1]
            trimmed = sum(t) / len(t)
        else:
            trimmed = mean
        return {"mean": mean, "max": vmax, "trimmed": trimmed,
                "spread": vmax - min(values)}

    def score_one(self, target_path: Path) -> FaceScore:
        if not self._references:
            raise RuntimeError("No references set. Call set_references() first.")
        n_refs = len(self._references)

        try:
            target_bytes = _read_bytes(target_path)
        except OSError as e:
            return FaceScore(str(target_path), 0.0, False, 0.0, 0,
                             error=f"read_error: {e}", n_references=n_refs)

        # Pre-check: does the target have any detectable face?
        # CompareFaces throws InvalidParameterException if not, so we check first
        # for a clean "no face" signal instead of an error.
        try:
            det = _call_with_retry(self.client.detect_faces, Image={"Bytes": target_bytes}, Attributes=["DEFAULT"])
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "ClientError")
            return FaceScore(str(target_path), 0.0, False, 0.0, 0,
                             error=f"detect_faces {code}: {str(e)[:120]}", n_references=n_refs)

        target_faces = det.get("FaceDetails", [])
        if not target_faces:
            return FaceScore(str(target_path), 0.0, False, 0.0, 0, n_references=n_refs)

        # One compare_faces call per reference. The detect_faces pre-check above
        # runs once regardless, so N references cost N+1 calls, not 2N.
        per_ref: dict[str, float] = {}
        best_confidence = 0.0
        n_faces = 0
        face_box_area = 0.0
        errors: list[str] = []

        for ref_name, ref_bytes in self._references:
            try:
                resp = _call_with_retry(
                    self.client.compare_faces,
                    SourceImage={"Bytes": ref_bytes},
                    TargetImage={"Bytes": target_bytes},
                    SimilarityThreshold=MIN_SIMILARITY_THRESHOLD,
                    QualityFilter=QUALITY_FILTER,
                )
            except ClientError as e:
                code = e.response.get("Error", {}).get("Code", "ClientError")
                errors.append(f"{ref_name}: {code}")
                per_ref[ref_name] = 0.0
                continue

            matches = resp.get("FaceMatches", [])
            unmatched = resp.get("UnmatchedFaces", [])
            n_faces = max(n_faces, len(matches) + len(unmatched))

            if matches:
                best = max(matches, key=lambda m: m["Similarity"])
                per_ref[ref_name] = float(best["Similarity"])
                best_confidence = max(best_confidence, float(best["Face"]["Confidence"]))
                bb = best["Face"].get("BoundingBox") or {}
                face_box_area = max(face_box_area,
                                    float(bb.get("Width", 0.0)) * float(bb.get("Height", 0.0)))
            elif unmatched:
                # Faces present but none matched this reference.
                per_ref[ref_name] = 0.0
                best_unmatched = max(unmatched, key=lambda f: f["Confidence"])
                best_confidence = max(best_confidence, float(best_unmatched["Confidence"]))
                bb = best_unmatched.get("BoundingBox") or {}
                face_box_area = max(face_box_area,
                                    float(bb.get("Width", 0.0)) * float(bb.get("Height", 0.0)))
            else:
                per_ref[ref_name] = 0.0

        if n_faces == 0:
            return FaceScore(str(target_path), 0.0, False, 0.0, 0,
                             error="; ".join(errors), n_references=n_refs)

        stats = self._stats(list(per_ref.values()))
        return FaceScore(
            image=str(target_path),
            similarity=stats["mean"],
            face_detected_in_target=True,
            target_face_confidence=best_confidence,
            n_faces_in_target=n_faces,
            error="; ".join(errors),
            per_reference=json.dumps({k: round(v, 2) for k, v in per_ref.items()}),
            n_references=n_refs,
            similarity_max=stats["max"],
            similarity_trimmed=stats["trimmed"],
            similarity_spread=stats["spread"],
            face_box_area=face_box_area,
        )

    def score_dir(self, image_dir: Path, exts=(".png", ".jpg", ".jpeg", ".webp")) -> Iterable[FaceScore]:
        for path in sorted(image_dir.iterdir()):
            if path.suffix.lower() in exts:
                yield self.score_one(path)


def _write_csv(out_path: Path, rows: Iterable[FaceScore]) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image", "similarity", "face_detected_in_target",
              "target_face_confidence", "n_faces_in_target", "error"]
    n = 0
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: getattr(row, k) for k in fields})
            n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True, help="Reference image (subject's face)")
    p.add_argument("--target", type=Path, help="Single target image (alternative to --image-dir)")
    p.add_argument("--image-dir", type=Path, help="Directory of generated images to score")
    p.add_argument("--out", type=Path, help="Output CSV path (for batch mode)")
    p.add_argument("--region", default="us-east-1", help="AWS region for Rekognition")
    args = p.parse_args(argv)

    scorer = FaceSimilarityScorer(region=args.region)
    try:
        scorer.set_reference(args.reference)
    except ReferenceImageError as e:
        log.error("Reference invalid: %s", e)
        return 2

    if args.target:
        result = scorer.score_one(args.target)
        # Print as a single CSV row to stdout, with header
        w = csv.DictWriter(sys.stdout,
                           fieldnames=["image", "similarity", "face_detected_in_target",
                                       "target_face_confidence", "n_faces_in_target", "error"])
        w.writeheader()
        w.writerow({k: getattr(result, k) for k in
                    ["image", "similarity", "face_detected_in_target",
                     "target_face_confidence", "n_faces_in_target", "error"]})
        return 0

    if not (args.image_dir and args.out):
        p.error("Use either --target for one image, or --image-dir+--out for batch.")

    if not args.image_dir.is_dir():
        log.error("Image dir does not exist: %s", args.image_dir)
        return 1

    log.info("Scoring images in %s against reference %s", args.image_dir, args.reference)
    n = _write_csv(args.out, scorer.score_dir(args.image_dir))
    log.info("Wrote %d rows to %s", n, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
