# Reproducing the study

From photos to scores, using the files in this repository. Each step points to the folder that holds the code. The study ran on one 48 GB NVIDIA L40S.

## 1. Build the dataset

Follow [`dataset/README.md`](dataset/README.md). Use photos of a person you have the rights to train on and who has agreed to it. The result is `datasets/processed/subject_n20/`: 20 face crops at 1024 × 1024, each with a caption file that starts with `ohwx`.

## 2. Get the configs

The 12 configs that ran are in `configs/rendered/`. To regenerate one, or make a new cell, see `scripts/render_config.py`. Every config reads the dataset from `../datasets/processed/subject_n20` and writes to `../outputs/l40s/subject`, relative to an ai-toolkit checkout inside this repository.

## 3. Train

The study used [ai-toolkit](https://github.com/ostris/ai-toolkit) at commit `f38de2a`, unmodified, with FLUX.1 [dev] in bf16 (no quantization).

```
git clone https://github.com/ostris/ai-toolkit.git
cd ai-toolkit
git checkout f38de2a
# install ai-toolkit's requirements as its README describes
SEED=42 python run.py ../configs/rendered/rnd2_r16_lr2e-4_n20_ts-sigmoid_drop0.0_l40s.yaml
cd ..
python scripts/_rename_final_checkpoint.py subject_rnd2_r16_lr2e-4_n20_ts-sigmoid_drop0.0_l40s l40s
```

- `SEED=42` matters: ai-toolkit seeds Python, NumPy and PyTorch from this variable, not from the config.
- A checkpoint is saved every 500 steps. The rename step gives the final checkpoint its step number, like the others.
- Read [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) first: several config settings (gradient accumulation, warmup, logging) did not do what they say, and the configs are published as they ran.
- The study's own launch scripts also checked the GPU, logged output and waited for the step-0 samples. They depend on the original machine and are not included; the command above is the training they ran.

## 4. Generate and score

See [`scripts/README.md`](scripts/README.md) for generating the 25 evaluation images of a checkpoint (FLUX.1 [dev] in 4-bit NF4, 20 steps, guidance 4.0, seed 42) and [`eval/README.md`](eval/README.md) for scoring them. Face scoring sends images to Amazon Rekognition: turn on the AWS AI services opt-out first and check it with `eval/check_ai_opt_out.py`.

## 5. Compare

Your bucket means should be comparable to `results/scores.csv`, one row per checkpoint and bucket. With a different person, expect different absolute numbers; the comparisons between configurations are what the report discusses.
