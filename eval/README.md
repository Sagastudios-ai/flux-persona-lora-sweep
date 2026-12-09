# Evaluation prompts and scoring

The prompts and the three scoring scripts are exactly the versions that scored the sweep. `check_ai_opt_out.py` was added for release and is not part of the scoring.

| File | What it does |
| --- | --- |
| `eval_prompts.json` | The 25 evaluation prompts, five per bucket (`identity_only`, `context_shift`, `style_shift`, `outfit_shift`, `product_conditioning`), and per-bucket weights for the composite that `aggregate.py` writes (the report does not use the composite; it keeps the two scores separate, report §4.4) |
| `aggregate.py` | Scores a folder of generated images with both scorers, then averages image → bucket → checkpoint; its composite columns are not used in the report |
| `face_similarity.py` | Face similarity with Amazon Rekognition `CompareFaces` against each reference photo; the image score is the mean over the references |
| `clip_score.py` | Cosine between the CLIP ViT-L/14 (OpenAI weights) image and prompt embeddings |
| `check_ai_opt_out.py` | Checks that the AWS account is opted out of AI service data use for Rekognition (see below) |

## Before you run face scoring: opt out of AWS data use

`face_similarity.py` sends face images to Amazon Rekognition. Unless your AWS account is opted out, AWS AI services may store and use that content to improve the service. The opt-out is an account setting, not an option on the API call, so the script cannot turn it on for you.

1. Turn it on in AWS Settings (Project → Actions → **Opt out of data use by AWS AI services**), or attach an AI services opt-out policy in AWS Organizations. See [AWS's instructions](https://docs.aws.amazon.com/accounts/latest/reference/opt-out-ai-data-use.html).
2. Confirm it with `python check_ai_opt_out.py`. It exits 0 only when the opt-out covers Rekognition.

## How a checkpoint was scored

1. **Generate.** One 1024 × 1024 image per prompt, seed 42, 20 steps, guidance 4.0, LoRA scale 1.0, with `[trigger]` replaced by `ohwx`. Files are named `<run_id>__<prompt_id>__seed42.png`. [`scripts/run_eval_inference.sh`](../scripts/run_eval_inference.sh) does this with [`inference/generate.py`](../inference/generate.py), the transformer in 4-bit NF4.
2. **Score.** `aggregate.py` reads the folder and writes `per_image_scores.csv`, `bucket_summary.csv` and `run_summary.csv`:

```
python aggregate.py \
  --image-dir path/to/generated \
  --prompts eval_prompts.json \
  --reference-dir path/to/reference_photos \
  --trigger ohwx \
  --out-dir path/to/scores
```

The sweep was scored against five held-out reference photos of the subject, which are not released. The table in [`results/scores.csv`](../results/scores.csv) holds the bucket means.

## Requirements

- PyTorch (the study used 2.7), `open_clip_torch` (3.3.0), Pillow, `boto3`
- AWS credentials allowed to call Rekognition `DetectFaces` and `CompareFaces` (and `organizations:DescribeEffectivePolicy` for the opt-out check), on an account opted out of AI service data use. Each image costs one `DetectFaces` call plus one `CompareFaces` call per reference photo.

See [`KNOWN_ISSUES.md`](../KNOWN_ISSUES.md) before reusing this code: the CLIP model loads with the wrong activation, and failed face detections score zero.
