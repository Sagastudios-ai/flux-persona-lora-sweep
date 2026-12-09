# Score table

`scores.csv` has one row per checkpoint and bucket: 98 checkpoints × 5 buckets = 490 rows. Every checkpoint was scored at LoRA scale 1.0 against the five held-out reference photos.

| Column | Meaning |
| --- | --- |
| `rank` | LoRA rank (alpha equals rank) |
| `learning_rate` | Constant learning rate after a 50-step warmup |
| `step` | Trainer step of the checkpoint; one step is one image (see [`KNOWN_ISSUES.md`](../KNOWN_ISSUES.md)) |
| `bucket` | `identity_only`, `context_shift`, `style_shift`, `outfit_shift` or `product_conditioning`, five prompts each. The report calls them the identity, context, style, outfit and product buckets |
| `face_similarity` | Mean over the bucket's five images of the face score (0 to 100). An image's face score is the mean Rekognition similarity across the five reference photos; no face found counts as 0. Two decimals. |
| `clip_cosine` | Mean over the bucket's five images of the cosine between the CLIP ViT-L/14 image embedding and the prompt embedding |

## Composite score (not used in the report)

`eval/aggregate.py` also writes a weighted composite per bucket and per checkpoint, using the bucket weights in [`eval/eval_prompts.json`](../eval/eval_prompts.json). The final report does not use it: it keeps face similarity and the CLIP score separate and never combines them (report §4.4), because a point of one is not worth a point of the other. This table therefore has no composite column. The report's CLIP score is `clip_cosine` × 250.
