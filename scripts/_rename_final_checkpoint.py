#!/usr/bin/env python3
"""Post-training helper: rename the unsuffixed final checkpoint to include
its step number, read from the safetensors metadata.

Usage: _rename_final_checkpoint.py <run_name> <hw>

Called from launch_train.sh after training completes. Non-fatal on any error.

Published unchanged. The study's launch_train.sh is not included; run this
by hand after a training run. It looks for the checkpoint under
<repo>/outputs/<hw>/<subject>/<run_name>/, where the published configs'
training_folder (../outputs/l40s/subject, relative to an ai-toolkit
checkout inside this repository) puts it. Evaluation names checkpoints by
step, so the final file needs its step in the name like every other one.
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path

try:
    from safetensors import safe_open
except ImportError:
    print("_rename_final_checkpoint: safetensors not importable, skipping", file=sys.stderr)
    sys.exit(0)


def main() -> int:
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <run_name> <hw>", file=sys.stderr)
        return 2

    run_name = sys.argv[1]
    hw = sys.argv[2]

    project_root = Path(__file__).resolve().parent.parent

    # Subject is what precedes the r<rank>_lr<lr>_n<n>_<hw> suffix.
    # Naming pattern: <subject>_r<rank>_lr<lr>_n<n>_<hw>
    parts = run_name.split("_")
    if len(parts) < 5 or parts[-1] != hw:
        print(f"_rename_final_checkpoint: unexpected run_name format {run_name!r}", file=sys.stderr)
        return 0
    # Handles both naming schemes (same pattern as launch_train_with_gate.sh):
    #   R1: <subject>_r<rank>_lr<lr>_n<n>_<hw>
    #   R2: <subject>_rnd2_r<rank>_lr<lr>_n<n>_ts-<type>_drop<rate>_<hw>
    m = re.match(
        r"^(?P<subj>.+?)(_rnd2)?_r\d+_lr[\d.e-]+_n\d+"
        r"(_ts-[a-z]+)?(_drop[\d.]+)?_" + re.escape(hw) + r"$", run_name)
    if not m:
        print(f"_rename_final_checkpoint: cannot derive subject from {run_name!r}",
              file=sys.stderr)
        return 0
    subject = m.group("subj")

    output_dir = project_root / "outputs" / hw / subject / run_name
    unsuf = output_dir / f"{run_name}.safetensors"

    if not unsuf.exists():
        print(f"_rename_final_checkpoint: no un-suffixed file at {unsuf}, nothing to do")
        return 0

    try:
        with safe_open(str(unsuf), framework="pt") as sf:
            meta = sf.metadata() or {}
            info = json.loads(meta.get("training_info", "{}"))
            step = info.get("step")
    except Exception as e:
        print(f"_rename_final_checkpoint: could not read metadata: {e}", file=sys.stderr)
        return 0

    if step is None:
        print(f"_rename_final_checkpoint: no step in metadata, skipping", file=sys.stderr)
        return 0

    new_path = output_dir / f"{run_name}_{str(step).zfill(9)}.safetensors"
    if new_path.exists():
        print(f"_rename_final_checkpoint: target already exists: {new_path}", file=sys.stderr)
        return 0

    unsuf.rename(new_path)
    print(f"_rename_final_checkpoint: {unsuf.name} -> {new_path.name} (step {step})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
