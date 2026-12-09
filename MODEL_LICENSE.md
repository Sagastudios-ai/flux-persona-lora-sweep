# Model license: FLUX.1 [dev]

This repository ships no FLUX.1 [dev] weights, no LoRA weights and no generated images. The code and configs here download and use FLUX.1 [dev], which is not covered by this repository's licenses.

- FLUX.1 [dev] is licensed by Black Forest Labs Inc. under the [FLUX [dev] Non-Commercial License v2.0](https://bfl.ai/legal/non-commercial-license-terms) (last revised November 25, 2025; the Hugging Face model page calls it the FLUX.1 [dev] Non-Commercial License). You must accept it before downloading the model from [Hugging Face](https://huggingface.co/black-forest-labs/FLUX.1-dev).
- Running `inference/generate.py`, `scripts/run_eval_inference.sh` or training with the configs in `configs/` uses the model under that license.
- A LoRA trained with these configs is a fine-tuned version of the model, which the license treats as a Derivative. It may be used only for non-commercial purposes unless you hold a commercial license from Black Forest Labs. If you distribute one, the license requires its attribution notice (Section 3(b)) and a statement that you modified the model (Section 3(c)).

For information, since this repository distributes no FLUX material: The FLUX [dev] Model is licensed by Black Forest Labs Inc. under the FLUX [dev] Non-Commercial License. Copyright Black Forest Labs Inc.

Other dependencies keep their own licenses. ostris/ai-toolkit (MIT) and the OpenAI CLIP ViT-L/14 weights loaded through open_clip are used but not included. Face similarity calls Amazon Rekognition under your own AWS agreement; see `eval/README.md` for the AI services opt-out.
