# Training configs

Every run trained FLUX.1 [dev] in bf16 on one NVIDIA L40S (48 GB) with [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) at commit `f38de2a`, unmodified.

| File | What it is |
| --- | --- |
| `_base.yaml` | Shared defaults for every run |
| `_l40s.yaml` | Settings for the L40S hardware tier |
| `subject_template_round2.yaml` | The sweep template, with `{{PLACEHOLDERS}}` for the swept values |
| `sweep_manifest_round2-screen_l40s.json` | The 12 cells as generated: rank, learning rate and step cap |
| `rendered/` | The 12 configs that ran: base, tier and template merged, placeholders filled |

Use the files in `rendered/`; they are complete and are what ran. [`scripts/render_config.py`](../scripts/render_config.py) produced them by merging base, tier and template; its docstring gives the command for each cell. Comments in `_base.yaml` also describe earlier rounds (ranks up to 64, a cosine schedule).

`_base.yaml` is the study's latest version, edited after Round 2: its logging block was renamed from `log` to `logging` and W&B turned off. Rendering today therefore differs from `rendered/` in exactly those two lines; every other line matches.

## What changed for publication

- The subject's name is replaced with `subject` in run names and paths, and a Weights & Biases account name is removed from a comment.
- Absolute paths from the training machine are removed from the manifest.
- Nothing else is changed. The dataset folder each config points to (`../datasets/processed/subject_n20`) is not released.

## Running a config

From an ai-toolkit checkout at `f38de2a`, point `folder_path` at your own images, each with a `.txt` caption that starts with the trigger `ohwx`, then run:

```
python run.py path/to/rendered/<config>.yaml
```

Read [`KNOWN_ISSUES.md`](../KNOWN_ISSUES.md) first: some settings in these files did not do what they say.
