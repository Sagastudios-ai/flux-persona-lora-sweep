"""
Render a final ai-toolkit YAML config from base + hardware + subject templates.

Pipeline:
  _base.yaml  --deep-merge-->  _<hw>.yaml  --deep-merge-->  subject (placeholders substituted)
  -> configs/rendered/<run_name without the subject prefix>.yaml

Published as it ran, except for the changes listed under "Changes for
publication" at the end of this docstring.

Usage:
    python render_config.py \
        --hw a10g \
        --subject j4ne \
        --trigger j4ne_smith \
        --dataset-path datasets/processed/j4ne_n20 \
        --n-images 20 \
        --rank 16 \
        --lr 1e-4

Run name is auto-derived as <subject>_r<rank>_lr<lr>_n<n_images>_<hw>.
--steps defaults to STEPS_BY_N_IMAGES:
    n10=1500, n20=2000, n30=2500, n40=3000
This was Round 1's rule and is superseded, not "locked": scaling steps with
n varies total compute alongside the axis under test, so a dataset-size
comparison built on it cannot attribute a gain to data quantity rather than
training duration - lesson [L3], and the reason Round 1's [F5] needed
redoing. Round 2 passes --steps explicitly; omitting it on a dataset-size
run reintroduces the confound.

Reproducing the published Round 2 configs (from the repository root):
    python scripts/render_config.py --round 2 --hw l40s --subject subject \
        --trigger ohwx --dataset-path datasets/processed/subject_n20 \
        --n-images 20 --rank 16 --lr 2e-4 --steps 3000
Step caps: 3000 for 2e-4, 4000 for 1e-4, 5000 for 5e-5 (rank 8 at 2e-4 was
later extended to 4000). Every file in configs/rendered/ is reproduced
this way except for two lines: _base.yaml was edited after Round 2, so its
logging block is now named 'logging' (the configs that ran say 'log') with
use_wandb false (they say true). See configs/README.md.

Changes for publication:
  - CONFIG_DIR is configs/ and OUT_DIR is configs/rendered/ (the study kept
    them in configs/ai-toolkit/ and configs/ai-toolkit/_generated/).
  - The output file name drops the "<subject>_" prefix, as the published
    files do. The run name inside the config is unchanged.
  - Round 1 needs subject_template.yaml and the t4/a10g tiers, which are
    not published.
  - This docstring's note on reproducing the Round 2 configs.
"""

from __future__ import annotations

import argparse
import copy
import logging
import re
import sys
from pathlib import Path

import yaml

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger("render_config")

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
OUT_DIR = CONFIG_DIR / "rendered"

VALID_HW = {"t4", "a10g", "l40s"}
VALID_N_IMAGES = {10, 20, 30, 40}

STEPS_BY_N_IMAGES = {10: 1500, 20: 2000, 30: 2500, 40: 3000}

# Full Sweep (analysis/project_report.md, Axis3-Steps / Axis5-TSSampling /
# Axis9-Consts):
# steps come from per-LR caps via --steps, not from STEPS_BY_N_IMAGES;
# timestep_type and LoRA dropout are named axes; training seed is recorded
# in meta and exported as SEED by the launcher.
VALID_TIMESTEP_TYPES = {"sigmoid", "shift", "linear"}
ROUND2_TRAINING_SEED_DEFAULT = 42

PLACEHOLDER_RE = re.compile(r"\{\{([A-Z_]+)\}\}")


def deep_merge(base: dict, override: dict) -> dict:
    """
    Recursively merge override into a copy of base.
    - dicts merge key-by-key
    - lists in override REPLACE lists in base (no element-merge)
    - scalars in override REPLACE scalars in base
    """
    out = copy.deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def merge_list_of_dicts_by_index(base_list: list, override_list: list) -> list:
    """
    Special-case: ai-toolkit has list-of-dicts under `process` and `datasets`
    where index 0 is the only entry but the override wants to PATCH it,
    not replace it. We merge dict-by-dict at each index.
    """
    out = []
    for i in range(max(len(base_list), len(override_list))):
        if i < len(base_list) and i < len(override_list):
            if isinstance(base_list[i], dict) and isinstance(override_list[i], dict):
                out.append(smart_deep_merge(base_list[i], override_list[i]))
            else:
                out.append(copy.deepcopy(override_list[i]))
        elif i < len(base_list):
            out.append(copy.deepcopy(base_list[i]))
        else:
            out.append(copy.deepcopy(override_list[i]))
    return out


def smart_deep_merge(base: dict, override: dict) -> dict:
    """
    Like deep_merge but recurses into specific known list-of-dicts paths
    so ai-toolkit's `process` and `datasets` arrays get patched rather than replaced.
    """
    out = copy.deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = smart_deep_merge(out[k], v)
        elif (
            k in out
            and isinstance(out[k], list)
            and isinstance(v, list)
            and all(isinstance(x, dict) for x in out[k])
            and all(isinstance(x, dict) for x in v)
        ):
            # Both lists-of-dicts — index-merge so override patches base entries
            out[k] = merge_list_of_dicts_by_index(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def substitute_placeholders(text: str, values: dict[str, str]) -> tuple[str, set[str]]:
    """
    Replace all {{NAME}} tokens in `text` with values[NAME].
    Returns (substituted_text, set_of_unfilled_placeholders).
    """
    unfilled = set()

    def repl(m: re.Match) -> str:
        name = m.group(1)
        if name in values:
            return str(values[name])
        unfilled.add(name)
        return m.group(0)

    out = PLACEHOLDER_RE.sub(repl, text)
    return out, unfilled


def _format_lr_for_run_name(lr: float) -> str:
    """1e-4 -> 'lr1e-4', 0.0001 -> 'lr1e-4'. Compact, filename-safe."""
    # Use scientific notation, strip trailing zeros, drop '+' on positive exponents
    s = f"{lr:.0e}"  # '1e-04' style
    # Normalize 'e-04' -> 'e-4', 'e+05' -> 'e5'
    mantissa, exp = s.split("e")
    exp_sign = "-" if exp.startswith("-") else ""
    exp_num = exp.lstrip("+-").lstrip("0") or "0"
    return f"{mantissa}e{exp_sign}{exp_num}"


def _round2_run_name(subject: str, rank: int, lr_tag: str, n_images: int,
                     timestep_type: str, lora_dropout: float, hw: str) -> str:
    # {subject}_rnd2_r{rank}_lr{lr}_n{n}_ts-{type}_drop{rate}_{hw}
    # drop rate with one decimal so the token is uniform: 0.0 -> 'drop0.0',
    # 0.1 -> 'drop0.1' ('%g' would emit 'drop0' for zero - inconsistent)
    return (f"{subject}_rnd2_r{rank}_lr{lr_tag}_n{n_images}"
            f"_ts-{timestep_type}_drop{lora_dropout:.1f}_{hw}")


def render(args: argparse.Namespace) -> Path:
    base_path = CONFIG_DIR / "_base.yaml"
    hw_path = CONFIG_DIR / f"_{args.hw}.yaml"
    subject_path = CONFIG_DIR / (
        "subject_template_round2.yaml" if args.round == 2 else "subject_template.yaml")

    for p in (base_path, hw_path, subject_path):
        if not p.exists():
            log.error("Missing template: %s", p)
            raise SystemExit(1)

    # Step 1: load base
    base = yaml.safe_load(base_path.read_text())
    # Step 2: load hardware override
    hw_override = yaml.safe_load(hw_path.read_text())

    # Step 3: build substitution values and render subject template
    lr_tag = _format_lr_for_run_name(args.lr)
    if args.round == 2:
        if args.steps is None:
            log.error("--steps is required for --round 2 (per-LR cap from generate_sweep)")
            raise SystemExit(1)
        steps = args.steps
        run_name = _round2_run_name(args.subject, args.rank, lr_tag, args.n_images,
                                    args.timestep_type, args.lora_dropout, args.hw)
    else:
        steps = args.steps if args.steps is not None else STEPS_BY_N_IMAGES[args.n_images]
        run_name = f"{args.subject}_r{args.rank}_lr{lr_tag}_n{args.n_images}_{args.hw}"

    # Convert a relative dataset path to point above ai-toolkit/'s CWD.
    # ai-toolkit's run.py executes from inside ai-toolkit/, so configs with a
    # bare relative path like 'datasets/processed/...' would resolve there,
    # not at the project root. Prepend '../' to lift one directory up.
    dataset_path = args.dataset_path
    if not dataset_path.startswith(("/", "..", "~")):
        dataset_path = f"../{dataset_path}"

    values = {
        "SUBJECT": args.subject,
        "TRIGGER": args.trigger,
        "DATASET_PATH": dataset_path,
        "N_IMAGES": str(args.n_images),
        "RANK": str(args.rank),
        "LR": f"{args.lr:.6g}",   # 1e-4 -> "0.0001" parseable as YAML float
        "STEPS": str(steps),
        "HW_TAG": args.hw,
        "RUN_NAME": run_name,
        "TIMESTEP_TYPE": args.timestep_type,
        "LORA_DROPOUT": f"{args.lora_dropout:.1f}",
        "TRAINING_SEED": str(args.training_seed),
    }

    raw_subject = subject_path.read_text()
    rendered_subject_text, unfilled = substitute_placeholders(raw_subject, values)
    if unfilled:
        log.error("Unfilled placeholders in subject template: %s", sorted(unfilled))
        raise SystemExit(1)

    try:
        subject_override = yaml.safe_load(rendered_subject_text)
    except yaml.YAMLError as e:
        log.error("Subject template did not parse as YAML after substitution:\n%s", e)
        log.error("Rendered text was:\n%s", rendered_subject_text)
        raise SystemExit(1)

    # Step 4: ALSO substitute placeholders in base (its sample prompts contain [trigger])
    # ai-toolkit doesn't substitute [trigger] natively, so we do it here.
    # Note: [trigger] in base is a literal that we replace with the actual trigger
    # token. This is distinct from {{...}} placeholders which are renderer-level.
    def _walk_substitute_trigger(obj):
        if isinstance(obj, dict):
            return {k: _walk_substitute_trigger(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_walk_substitute_trigger(x) for x in obj]
        if isinstance(obj, str):
            return obj.replace("[trigger]", args.trigger).replace(
                "SUBJECT_PLACEHOLDER", args.subject
            ).replace(
                "HW_PLACEHOLDER", args.hw
            )
        return obj

    base = _walk_substitute_trigger(base)

    # Step 5: merge base <- hw_override <- subject_override
    merged = smart_deep_merge(base, hw_override)
    merged = smart_deep_merge(merged, subject_override)

    # Step 6: write
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_name = run_name.removeprefix(f"{args.subject}_")
    out_path = OUT_DIR / f"{out_name}.yaml"
    out_path.write_text(yaml.safe_dump(merged, sort_keys=False, default_flow_style=False))
    log.info("Wrote %s", out_path)
    return out_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hw", required=True, choices=sorted(VALID_HW),
                   help="Hardware tier: t4 | a10g | l40s")
    p.add_argument("--subject", required=True,
                   help="Short subject identifier (e.g. 'j4ne')")
    p.add_argument("--trigger", required=True,
                   help="LoRA trigger token (e.g. 'j4ne_smith')")
    p.add_argument("--dataset-path", required=True,
                   help="Path to processed dataset folder")
    p.add_argument("--n-images", type=int, required=True, choices=sorted(VALID_N_IMAGES),
                   help="Dataset size: 10|20|30|40 (drives step count)")
    p.add_argument("--rank", type=int, required=True, choices=[4, 8, 16, 32, 64],
                   help="LoRA rank (alpha is set equal). 4 added for Round 2 (A1)")
    p.add_argument("--lr", type=float, required=True,
                   help="Base learning rate (e.g. 1e-4)")
    p.add_argument("--round", type=int, default=1, choices=[1, 2],
                   help="Experiment round. 2 selects subject_template_round2.yaml "
                        "(constant_with_warmup LR, explicit timestep_type, LoRA "
                        "dropout, training seed, saves 20) and the rnd2 run-name "
                        "scheme with ts-/drop tokens")
    p.add_argument("--steps", type=int, default=None,
                   help="Total training steps. Required for --round 2 (per-LR cap); "
                        "for round 1 overrides STEPS_BY_N_IMAGES if given")
    p.add_argument("--timestep-type", default="sigmoid",
                   choices=sorted(VALID_TIMESTEP_TYPES),
                   help="Flow-matching timestep sampling (A5). Round 2 only")
    p.add_argument("--lora-dropout", type=float, default=0.0,
                   help="LoRA dropout rate (A5 arm). Round 2 only")
    p.add_argument("--training-seed", type=int, default=ROUND2_TRAINING_SEED_DEFAULT,
                   help="Recorded in meta.training_seed; exported as SEED by the "
                        "launcher. Round 2 only")
    args = p.parse_args(argv)

    out = render(args)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
