#!/usr/bin/env bash
# Generate one image per eval prompt against a trained LoRA.
#
# Usage:
#   ./scripts/run_eval_inference.sh <run_id> <lora_path> <lora_scale> <seed> <hw> [trigger]
#
# Pass 'none' as <lora_path> to generate from the base model with no
# adapter - the reference measurement for what personalization costs in
# prompt adherence. <trigger> defaults to 'ohwx'.
#
# Output: one image per prompt at
#   <repo>/eval/runs/<hw>/<run_id>/images/<run_id>__<prompt_id>__seed<N>.png
#
# The sweep ran this as
#   run_eval_inference.sh <run>_step<N>_s1.0 <checkpoint> 1.0 42 l40s
# for every 500-step checkpoint: 25 images, LoRA scale 1.0, seed 42 for
# every prompt, the transformer in 4-bit NF4. Each prompt is a separate
# Python process, so the model loads 25 times per checkpoint.
#
# Changes for publication: the prompts path is eval/eval_prompts.json and the
# generator is inference/generate.py (the study's inference/pipeline.py with
# its unused ControlNet and IP-Adapter removed, so the --no-controlnet and
# --no-ip-adapter flags are gone). The study's virtual-environment check
# (_venv_check.sh) is dropped: activate your own environment first. A
# comment about passing a real name as the trigger is removed.

set -euo pipefail

RUN_ID="${1:?usage: $0 <run_id> <lora_path> <lora_scale> <seed> <hw>}"
LORA_PATH="${2:?lora_path required}"
LORA_SCALE="${3:?lora_scale required}"
SEED="${4:?seed required}"
HW="${5:?hw required (a10g|l40s)}"

# Fail early if the LoRA file doesn't exist, so we get a clear error
# instead of a cryptic failure inside the inference pipeline 30s later.
# 'none' is the deliberate no-adapter case and skips the check.
if [[ "${LORA_PATH}" != "none" && ! -f "${LORA_PATH}" ]]; then
    echo "ERROR: LoRA file not found: ${LORA_PATH}" >&2
    exit 1
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROMPTS_JSON="${PROJECT_ROOT}/eval/eval_prompts.json"
TRIGGER="${6:-ohwx}"
PRODUCT="perfume bottle"
OUT_DIR="${PROJECT_ROOT}/eval/runs/${HW}/${RUN_ID}/images"

mkdir -p "${OUT_DIR}"

echo "Run ID: ${RUN_ID}"
echo "LoRA:   ${LORA_PATH} (scale=${LORA_SCALE})"
echo "Seed:   ${SEED}"
echo "HW:     ${HW}"
echo "Output: ${OUT_DIR}"

# Iterate prompts via python (handles JSON properly)
python3 - "${PROMPTS_JSON}" "${TRIGGER}" "${PRODUCT}" <<'PYEOF' | while IFS='|' read -r NUM TOTAL PID PROMPT; do
import json, sys
prompts_json, trigger, product = sys.argv[1], sys.argv[2], sys.argv[3]
with open(prompts_json) as f:
    data = json.load(f)
total = len(data["prompts"])
for i, p in enumerate(data["prompts"], start=1):
    text = p["text"].replace("[trigger]", trigger).replace("[PRODUCT]", product)
    print(f"{i}|{total}|{p['id']}|{text}")
PYEOF
    OUT_FILE="${OUT_DIR}/${RUN_ID}__${PID}__seed${SEED}.png"
    if [[ -f "${OUT_FILE}" ]]; then
        echo "  [${NUM}/${TOTAL}] skip (exists): ${PID}"
        continue
    fi
    echo "  [${NUM}/${TOTAL}] → ${PID}: ${PROMPT}"
    # No-adapter runs omit the flags entirely rather than passing an
    # empty path, so the generator takes its no-LoRA branch.
    LORA_ARGS=(--lora "${LORA_PATH}" --lora-scale "${LORA_SCALE}")
    if [[ "${LORA_PATH}" == "none" ]]; then
        LORA_ARGS=()
    fi
    python "${PROJECT_ROOT}/inference/generate.py" \
        --prompt "${PROMPT}" \
        "${LORA_ARGS[@]}" \
        --quantize 4bit \
        --seed "${SEED}" \
        --steps 20 \
        --guidance 4.0 \
        --width 1024 \
        --height 1024 \
        --out "${OUT_FILE}" 2>&1 | tail -3
done

echo
echo "Done. $(find "${OUT_DIR}" -maxdepth 1 -name '*.png' | wc -l) images at ${OUT_DIR}"
