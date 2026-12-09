"""
Generate one FLUX.1 [dev] image, with or without a LoRA.

This is the code path that produced every scored image in the sweep, cut
down from the study's inference/pipeline.py. The study file also supported
a ControlNet and an IP-Adapter; the evaluation turned both off
(--no-controlnet --no-ip-adapter), so they are removed here. Nothing on the
path that ran is changed:

* The transformer loads in 4-bit NF4 (bitsandbytes, bf16 compute) by
  default, as in the sweep, and the pipeline then uses
  enable_model_cpu_offload(). --quantize none keeps bf16 on the GPU.
  Training ran in bf16; see KNOWN_ISSUES.md.
* The LoRA loads with load_lora_weights(). A scale other than 1.0 is passed
  through joint_attention_kwargs; the sweep used 1.0.
* The noise comes from a CPU torch.Generator seeded with --seed.
* The defaults below (24 steps, guidance 3.5) are the study file's own. The
  sweep always passed --steps 20 --guidance 4.0 --width 1024 --height 1024
  through scripts/run_eval_inference.sh.

Usage
-----
    python inference/generate.py \\
        --prompt "ohwx, a woman ..." \\
        --lora path/to/<run>_000003000.safetensors \\
        --quantize 4bit --seed 42 --steps 20 --guidance 4.0 \\
        --out out.png

Omit --lora to generate from the base model.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import torch
from PIL import Image

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger("inference.generate")

FLUX_MODEL = "black-forest-labs/FLUX.1-dev"

DEFAULT_GUIDANCE = 3.5
DEFAULT_STEPS = 24
DEFAULT_RESOLUTION = 1024


def build_pipeline(quantize: str = "4bit", device: str = "cuda"):
    """FLUX.1 [dev] text-to-image pipeline, transformer optionally in NF4."""
    from diffusers import BitsAndBytesConfig, FluxPipeline, FluxTransformer2DModel

    if quantize not in {"4bit", "none"}:
        raise ValueError(f"quantize must be '4bit' or 'none', got {quantize!r}")

    pipe_kwargs: dict = dict(torch_dtype=torch.bfloat16)
    if quantize == "4bit":
        log.info("Loading transformer in 4-bit NF4 ...")
        tf_quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        pipe_kwargs["transformer"] = FluxTransformer2DModel.from_pretrained(
            FLUX_MODEL, subfolder="transformer",
            quantization_config=tf_quant, torch_dtype=torch.bfloat16,
        )

    pipe = FluxPipeline.from_pretrained(FLUX_MODEL, **pipe_kwargs)

    if quantize == "4bit":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    log.info("Pipeline ready (quantize=%s).", quantize)
    return pipe


@torch.no_grad()
def generate(
    pipe,
    prompt: str,
    lora_path: Optional[Path] = None,
    lora_scale: float = 1.0,
    seed: int = 42,
    num_inference_steps: int = DEFAULT_STEPS,
    guidance_scale: float = DEFAULT_GUIDANCE,
    width: int = DEFAULT_RESOLUTION,
    height: int = DEFAULT_RESOLUTION,
) -> Image.Image:
    if lora_path is not None:
        log.info("Loading LoRA: %s", lora_path)
        pipe.load_lora_weights(str(lora_path))

    kwargs: dict = dict(
        prompt=prompt,
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=torch.Generator("cpu").manual_seed(seed),
    )
    if lora_path is not None and lora_scale != 1.0:
        kwargs["joint_attention_kwargs"] = {"scale": lora_scale}

    return pipe(**kwargs).images[0]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompt", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lora", type=Path, default=None, help="Path to LoRA .safetensors")
    p.add_argument("--lora-scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--guidance", type=float, default=DEFAULT_GUIDANCE)
    p.add_argument("--width", type=int, default=DEFAULT_RESOLUTION)
    p.add_argument("--height", type=int, default=DEFAULT_RESOLUTION)
    p.add_argument("--quantize", choices=["4bit", "none"], default="4bit")
    args = p.parse_args(argv)

    pipe = build_pipeline(quantize=args.quantize)
    img = generate(
        pipe,
        prompt=args.prompt,
        lora_path=args.lora,
        lora_scale=args.lora_scale,
        seed=args.seed,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        width=args.width,
        height=args.height,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    img.save(args.out)
    log.info("Saved %s (%dx%d)", args.out, img.width, img.height)
    return 0


if __name__ == "__main__":
    sys.exit(main())
