# Dataset

The three scripts that turned raw photos into the training set. No photos are published: they show a real, identifiable person. To reproduce the study, run these scripts on photos of a person you have the rights to train on and who has agreed to it.

| Step | File | What it does |
| --- | --- | --- |
| 1 | `prepare_dataset.py` | Detects faces with RetinaFace, rejects photos with no face, two similar-sized faces or a face under 200 px, crops a square around the face (padding 1.5), resizes to 1024 × 1024 and drops near-duplicates by perceptual hash. Writes `_prep_manifest.csv` with the reason for every rejection |
| 2 | `caption_dataset.py` | Captions each crop with Qwen2-VL-2B-Instruct in one sentence about pose, expression, clothing and setting, without names, and writes `<image>.txt` starting with the trigger token |
| 3 | `make_subsets.py` | Shuffles the captioned set once (seed 42) and copies nested subsets of 10, 20 and 30 images, so a larger subset adds images rather than swapping them |

## As run in the study

- 39 candidate photos, picked by hand, went in; 30 crops came out of step 1.
- Step 2 ran with `--trigger ohwx` and the default instruction, with greedy decoding.
- Step 3 ran with `--sizes 10 20 30 --seed 42`. The 12 published configs train on the 20-image subset, `datasets/processed/subject_n20`.
- Evaluation compared generated faces against 5 further photos of the same person that are not in the training set.

Not published: the script that downloaded the photos, the attribution records and the script that built the reference set. They record where this person's photos came from and do not change how the method works.

## Commands

```
python dataset/prepare_dataset.py --raw-dir datasets/raw/subject --processed-dir datasets/processed/subject
python dataset/caption_dataset.py --processed-dir datasets/processed/subject --trigger ohwx
python dataset/make_subsets.py --processed-dir datasets/processed/subject \
  --output-base datasets/processed/subject --sizes 10 20 30 --seed 42
```

## Requirements

Pillow, NumPy, `retina-face` and `imagehash` for step 1; PyTorch and `transformers` with Qwen2-VL support for step 2. Step 3 needs only the standard library.
