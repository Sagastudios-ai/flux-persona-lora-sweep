# Training a Persona LoRA on FLUX.1 [dev]: Choose the Learning Rate, Not the Rank, and Stop Once the Face Stops Improving

Data and code for a LoRA sweep on FLUX.1 [dev]. Twelve configurations (LoRA rank 4, 8, 16 or 32 at learning rate 2×10⁻⁴, 1×10⁻⁴ or 5×10⁻⁵) were trained on 20 licensed training images of one person and saved every 500 steps. Each of the 98 checkpoints was scored on 25 held-out prompts for identity fidelity (face similarity, Amazon Rekognition) and prompt adherence (CLIP score, ViT-L/14).

The technical report is [`flux-persona-lora-tech-report.pdf`](flux-persona-lora-tech-report.pdf).

## What's in this repository

| Path | Contents |
| --- | --- |
| [`flux-persona-lora-tech-report.pdf`](flux-persona-lora-tech-report.pdf) | The technical report |
| [`dataset/`](dataset/) | Scripts that turned raw photos into the training set: face crop, captions, nested subsets. No photos are included. |
| [`configs/`](configs/) | The ai-toolkit base config, the L40S hardware settings, the sweep template, the sweep manifest and the 12 rendered training configs |
| [`eval/`](eval/) | The 25 evaluation prompts and the scoring scripts (face similarity, CLIP score, aggregation), as run |
| [`scripts/`](scripts/) | The config renderer, the image-generation driver and the checkpoint-renaming helper |
| [`inference/`](inference/) | The FLUX generation code that produced every scored image |
| [`results/scores.csv`](results/scores.csv) | Face similarity and CLIP cosine per bucket for all 98 checkpoints |
| [`figures/`](figures/) | The report's 12 images: one diagram and 11 charts |
| [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) | Known problems in the configs and the scoring code |
| [`REPRODUCE.md`](REPRODUCE.md) | Step-by-step guide from photos to scores |

## License

Copyright 2026 Saagas Inc. The code and the words are under two different licenses:

| Files | License |
| --- | --- |
| Code: every `.py` and `.sh` file (`dataset/`, `eval/`, `inference/`, `scripts/`) | [Apache License 2.0](LICENSE) |
| Configs: every `.yaml` and `.json` file in `configs/` | [Apache License 2.0](LICENSE) |
| Data: `results/scores.csv` and `eval/eval_prompts.json` | [CC BY 4.0](LICENSE-CC-BY-4.0) |
| Figures: `figures/*.png` | [CC BY 4.0](LICENSE-CC-BY-4.0) |
| Report: `flux-persona-lora-tech-report.pdf` | [CC BY 4.0](LICENSE-CC-BY-4.0) |
| Text: every `.md` file, including this README, `REPRODUCE.md`, `KNOWN_ISSUES.md` and the READMEs inside code folders, and `CITATION.cff` | [CC BY 4.0](LICENSE-CC-BY-4.0) |

**The model is not covered by either.** This repository contains no FLUX.1 [dev] weights and no LoRA weights. FLUX.1 [dev] is under the FLUX [dev] Non-Commercial License (v2.0) from Black Forest Labs, and any LoRA trained with these configs is a non-commercial Derivative. See [MODEL_LICENSE.md](MODEL_LICENSE.md). [NOTICE](NOTICE) lists third-party notices.

To cite this work, use [CITATION.cff](CITATION.cff).

## Not released

- **Training and reference photos.** They show a real, identifiable person, and some of their licenses carry attribution or share-alike terms if the photos are shown.
- **The LoRA weights.** They render the subject's face.
- **Generated images.** Every image the sweep scored shows the subject; every figure here is a chart or diagram.
- **The subject's name.** It is kept out of the text, the file names and the data.
- **The study's internal notes.** Some code and config comments cite them (for example `analysis/project_report.md`, or tags such as `[L3]` and `A8`). They are working notes and are not released; the report covers what they found.
