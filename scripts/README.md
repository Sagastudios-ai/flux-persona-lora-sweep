# Scripts

Three scripts from the study, enough to see how each config and each scored image was made. The orchestrator, launchers and environment checks are not included: they depend on the original training machine. The dataset scripts are in `dataset/`; the script that downloaded the photos is not included, because it records where this person's photos came from. `REPRODUCE.md` gives the training command the launchers ran.

| File | What it does |
| --- | --- |
| `render_config.py` | Merges `configs/_base.yaml`, the hardware tier and `subject_template_round2.yaml` into one config per cell, written to `configs/rendered/` |
| `run_eval_inference.sh` | Generates one image per evaluation prompt for a checkpoint by calling `inference/generate.py` once per prompt |
| `_rename_final_checkpoint.py` | Renames ai-toolkit's final `<run>.safetensors` to `<run>_<step>.safetensors`, reading the step from its metadata, so every checkpoint carries its step |

Each file says at its top what changed for publication: paths that matched the study's folder layout, and the removal of code no published result used.

## How one checkpoint was evaluated

```
scripts/run_eval_inference.sh <run>_step<N>_s1.0 <checkpoint>.safetensors 1.0 42 l40s
python eval/aggregate.py --image-dir eval/runs/l40s/<run>_step<N>_s1.0/images \
  --prompts eval/eval_prompts.json --reference-dir <reference photos> \
  --trigger ohwx --out-dir eval/runs/l40s/<run>_step<N>_s1.0/results_testset
```

## Requirements

`render_config.py` needs PyYAML. Generation needs PyTorch, diffusers, bitsandbytes and access to `black-forest-labs/FLUX.1-dev` on Hugging Face.
