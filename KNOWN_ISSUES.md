# Known issues

The configs and scoring code are published as they ran, including their mistakes. This file lists the problems we know about. The report's §7 (Limitations) covers what they mean for the results.

## Training configs

1. **Gradient accumulation does not happen.** The configs set `batch_size: 1` with `gradient_accumulation_steps: 4`. From reading the trainer code (ostris/ai-toolkit at commit `f38de2a`), the trainer clears the gradients at the start of every iteration. Each weight update therefore uses the gradient of one image, and three of every four gradients are discarded. One trainer step is one image; the weights update every fourth step, so 3,000 steps are 750 updates.
2. **`lr_warmup_steps` is ignored.** ai-toolkit never reads that key. The warmup that ran is `lr_scheduler_params.num_warmup_steps: 50`, and because the scheduler advances every step, it lasts about 12 weight updates.
3. **No run logged to Weights & Biases.** The rendered configs name the logging block `log`, but the trainer reads `logging`, so `use_wandb: true` had no effect. Loss curves exist only in the training logs, which are not released.
4. **Optimizer settings come from defaults, not the configs.** bitsandbytes `adamw8bit` ran with eps 1e-6 (set by the trainer), betas 0.9 and 0.999 and weight decay 0.01 (library defaults), and gradient clipping at 1.0. None of these is written in the configs.
5. **The seed travels outside the config.** The study's launch script (not included — `REPRODUCE.md` shows the command) exported `meta.training_seed` (42) as the `SEED` environment variable, which ai-toolkit uses to seed Python, NumPy and PyTorch.
6. **One cell ran longer than its cap.** Rank 8 at 2×10⁻⁴ was extended from 3,000 to 4,000 steps after the first pass. Its rendered config shows 4,000; the sweep manifest still shows the original 3,000. This is why the sweep has 98 checkpoints rather than 96.

## Scoring code

1. **CLIP loads with the wrong activation.** `clip_score.py` calls `open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")`. With open_clip_torch 3.3.0 this builds the model with GELU, not the QuickGELU the OpenAI weights were trained with, so absolute cosines are not comparable to published ViT-L/14 results. `ViT-L-14-quickgelu` is the matching model name.
2. **The CLIP text includes the trigger.** The prompt scored against each image still contains the trigger token `ohwx`.
3. **Rekognition cannot be pinned to a model version.** It is a hosted service, so re-scoring the same images may not give the same numbers. A re-scoring pass during the study moved face scores by up to 0.05.
4. **Failures score zero.** An image with no detected face, or a Rekognition API error, gets face similarity 0, and that 0 enters the bucket mean.
5. **Rekognition is not specified for painted or animated faces.** The style bucket's prompts (oil painting, charcoal, anime, watercolor, film photograph) put part of its face score outside what the service is designed for.
6. **The product prompts hard-code the trigger.** Prompts `pr_01` to `pr_05` contain `ohwx` instead of `[trigger]`, so `--trigger` does not change them. The `[PRODUCT]` substitution in `aggregate.py` has been unused since prompts version 2.1.
7. **`aggregate.py` writes a composite the report does not use.** It combines face similarity and the CLIP score with the bucket weights in `eval_prompts.json` (about 52% face similarity by construction). The final report keeps the two scores separate and never combines them (report §4.4); ignore the `mean_composite` and `*_composite` columns.

## Evaluation design

These are choices, not bugs, but they limit what the scores can show.

- One training seed, and one generation seed (42) for every prompt, so all 25 prompts start from the same noise.
- One image per prompt per checkpoint, five per bucket.
- The frontier and its knee are found on the same 25 prompts they are reported on.
- Images were generated with the transformer quantized to 4-bit NF4 (20 steps, guidance 4.0, LoRA scale 1.0), while training ran in bf16 (`inference/generate.py` defaults to `--quantize 4bit`; `none` gives bf16). Each prompt ran in its own process.
