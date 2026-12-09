"""
Generate captions for processed dataset images using Qwen2-VL-2B-Instruct.

Reads images from --processed-dir, prompts Qwen2-VL with a captioning-tuned
instruction, prepends the trigger token, and writes <image>.txt sidecar
files in the format ai-toolkit expects.

We chose Qwen2-VL-2B-Instruct after Florence-2 and Moondream2 both failed on
transformers 5.x due to custom-code drift. Qwen2-VL is built natively into
transformers (no `trust_remote_code`), so it stays compatible across versions.
The 2B variant fits T4 (~5 GB at bf16) and per-image latency is ~1-3s.

The default instruction asks for "a person", "a woman" or "a man" and no
names, so the trigger token alone carries the identity.

Example caption sidecar (for img_001.jpg):
    ohwx, a woman with brown hair wearing a black dress, smiling at the camera

Usage:
    python dataset/caption_dataset.py \
        --processed-dir datasets/processed/subject \
        --trigger ohwx

Published for the study's release. Changed for publication: this docstring
and the --trigger help example. The study captioned with --trigger ohwx and
the default prompt, with greedy decoding (do_sample=False).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger("caption_dataset")

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"

# Prompt designed for LoRA-training captions:
# - Concise, single-sentence
# - Describes pose, expression, clothing, setting
# - Avoids naming the subject (so the trigger token does the identity work)
DEFAULT_PROMPT = (
    "Describe this image in one concise sentence. Focus on the person's pose, "
    "expression, clothing, and setting. Refer to the subject as 'a person', "
    "'a woman', or 'a man' — do not use names."
)


def _load_qwen(device: str):
    import torch
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

    log.info("Loading %s on %s ...", MODEL_ID, device)
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    if device == "cuda":
        model = model.to("cuda")
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    return model, processor


def _caption_one(model, processor, image, prompt: str, device: str, max_new_tokens: int = 96) -> str:
    """Run Qwen2-VL on one PIL image with the given text prompt. Returns generated text."""
    import torch

    conversation = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": prompt},
        ],
    }]
    text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(text=[text_prompt], images=[image], padding=True, return_tensors="pt")
    inputs = inputs.to(device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    # Strip the prompt tokens
    trimmed = [out_ids[len(in_ids):]
               for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    out = processor.batch_decode(trimmed, skip_special_tokens=True,
                                 clean_up_tokenization_spaces=True)[0]
    return out.strip()


def _clean_caption(caption: str) -> str:
    """Strip common LLM tics from the caption to keep training text clean."""
    c = caption.strip()
    for prefix in (
        "The image shows ", "The image depicts ", "This image shows ",
        "This is a photo of ", "An image of ", "This image is of ",
        "The photo shows ", "A photo of ", "Here is a photo of ",
        "In this image, ", "The picture shows ",
    ):
        if c.lower().startswith(prefix.lower()):
            c = c[len(prefix):]
            break
    # Strip surrounding quotes if any (Qwen sometimes adds them)
    c = c.strip().strip('"').strip("'")
    # Lowercase first character if it's a sentence-cap, keep proper nouns alone
    if c and c[0].isupper() and not c.split()[0].isupper():
        c = c[0].lower() + c[1:]
    # Trailing period
    c = c.rstrip(".").rstrip()
    return c


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed-dir", type=Path, required=True)
    p.add_argument("--trigger", required=True,
                   help="LoRA trigger token to prepend, e.g. 'ohwx'")
    p.add_argument("--prompt", default=DEFAULT_PROMPT,
                   help="Caption instruction; overrides the default LoRA-tuned prompt")
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--device", default=None,
                   help="cuda | cpu (default: auto-detect)")
    p.add_argument("--overwrite", action="store_true",
                   help="Recaption images that already have .txt sidecars")
    p.add_argument("--dry-run", action="store_true",
                   help="Run captioning but don't write .txt sidecars")
    args = p.parse_args(argv)

    if not args.processed_dir.is_dir():
        log.error("processed-dir does not exist: %s", args.processed_dir)
        return 1

    try:
        import torch
        from PIL import Image  # noqa: F401
    except ImportError as e:
        log.error("Missing dep: %s", e)
        return 1

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    exts = {".jpg", ".jpeg", ".png", ".webp"}
    imgs = sorted([p for p in args.processed_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in exts])
    log.info("Found %d images in %s", len(imgs), args.processed_dir)

    to_caption = []
    for img_path in imgs:
        sidecar = img_path.with_suffix(".txt")
        if sidecar.exists() and not args.overwrite:
            log.info("  skip (exists): %s", sidecar.name)
            continue
        to_caption.append(img_path)
    log.info("Will caption %d images", len(to_caption))

    if not to_caption:
        log.info("Nothing to do.")
        return 0

    model, processor = _load_qwen(device)

    from PIL import Image
    t_start = time.time()
    n_ok = 0
    n_failed = 0

    for i, img_path in enumerate(to_caption, start=1):
        try:
            img = Image.open(img_path).convert("RGB")
            raw_caption = _caption_one(model, processor, img, args.prompt,
                                       device, args.max_new_tokens)
            clean = _clean_caption(raw_caption)
            sidecar_text = f"{args.trigger}, {clean}"

            sidecar = img_path.with_suffix(".txt")
            if not args.dry_run:
                sidecar.write_text(sidecar_text + "\n")
            log.info("  [%d/%d] %s -> %s",
                     i, len(to_caption), img_path.name, sidecar_text[:120])
            n_ok += 1
        except Exception as e:
            log.error("  [%d/%d] %s FAILED: %s", i, len(to_caption), img_path.name, e)
            n_failed += 1

    elapsed = time.time() - t_start
    log.info("Captioned %d images in %.1fs (%.1fs/image), %d failed",
             n_ok, elapsed, elapsed / max(n_ok, 1), n_failed)
    return 1 if n_failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
