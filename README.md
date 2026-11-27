# Karyo-T

A 6M-parameter Vision Transformer, trained from scratch, that detects mitotic figures in H&E histology on tumour types it has never seen.

*karyon* (Greek): nucleus. *Karyokinesis*: the division of the nucleus, that is, mitosis.

Karyo-T is a ViT-Tiny with a convolutional stem, 2D rotary positions, four register tokens instead of a class token, and a multi-level neck that predicts a heatmap of mitosis centres at stride 8. It is trained on MIDOG++ with one tumour type left out, with mined hard negatives, an exponential moving average of the weights and distillation from a same-size CNN, and it is scored once on the tumour type it never saw.

Paper: [diegogrebate.com/research/karyo-t](https://diegogrebate.com/research/karyo-t)

## Results

Micro F1 on the MIDOG++ test regions of the left-out tumour type, mean ± sd over 3 seeds, each model at the threshold chosen on validation regions of the six training tumours:

| Model | Parameters | Canine lymphoma | Human neuroendocrine tumour | Human melanoma |
|---|---|---|---|---|
| Same-size CNN | 6.1M | 0.547 ± 0.030 | 0.564 ± 0.035 | 0.774 ± 0.023 |
| YOLO11m (from scratch) | 20.1M | 0.652 ± 0.018 | 0.598 ± 0.007 | 0.788 ± 0.022 |
| Frozen hibou-b + Karyo-T's neck and heads | 86.4M | 0.699 ± 0.031 | 0.641 ± 0.007 | 0.813 ± 0.004 |
| **Karyo-T** | **6.05M** | **0.675 ± 0.013** | **0.619 ± 0.008** | **0.809 ± 0.004** |

After Holm correction over all comparisons, Karyo-T is ahead of the same-size CNN on canine lymphoma, and its differences from YOLO11m and hibou-b are not significant on any fold. The intervals are too wide to show that it is equivalent to them. All models were trained on one Apple M5 laptop. Two caveats on the baselines: YOLO11m was trained from scratch (no COCO weights) and saw under a third of Karyo-T's training windows, and hibou-b's backbone was pretrained on external pathology slides.

## Weights

One Karyo-T per left-out tumour type, on the [Releases](../../releases) page. Each is the seed with the best validation score of its three (the same score that picks checkpoints during training); the held-out test set played no part in the choice.

| File | Left out | Seed | Threshold | Held-out F1 | Precision | Recall |
|---|---|---|---|---|---|---|
| `karyo-t_canine-lymphoma.pt` | canine lymphoma | 1 | 0.43 | 0.689 | 0.884 | 0.564 |
| `karyo-t_human-neuroendocrine-tumor.pt` | human neuroendocrine tumour | 1 | 0.41 | 0.628 | 0.605 | 0.652 |
| `karyo-t_human-melanoma.pt` | human melanoma | 2 | 0.39 | 0.805 | 0.811 | 0.800 |

Download them into `weights/`. Each file holds the weights, the input normalisation and the threshold. For images of a new tumour type, any of the three is a reasonable start; each was trained on six of the seven MIDOG++ tumour types.

SHA-256:

```
11b9e5e99542af505728948e469287e48d2c869d66e0af6991a2a367d6dd9685  karyo-t_canine-lymphoma.pt
eb78638a6d0e69f2cf58aa2122f7f9387b272b4c32a64b406f4762e258f32ade  karyo-t_human-neuroendocrine-tumor.pt
1c8df18f8b5756a462dc75a384b27bc754d47b0a14cf6e0a5542ca45ab78ba3b  karyo-t_human-melanoma.pt
```

## Install

```bash
git clone https://github.com/vairoxlabs/karyo-t karyo && cd karyo
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Python 3.11 or later and PyTorch 2.6 or later. Training and inference run on Apple silicon (`mps`), CUDA or the CPU; the device is picked automatically, or set with `--device`.

## Detect mitoses in your own images

```bash
python scripts/predict.py weights/karyo-t_canine-lymphoma.pt slide_region.tif other.png --out detections.csv
```

Writes one row per detection: image, x, y (column and row in image pixels) and score. Images should be 8-bit RGB at about the resolution of MIDOG++ (0.23 to 0.26 µm per pixel, a 40x scan); resample other resolutions first. The model was trained and tested on regions of about 2 mm², not whole slides, and it is a research model, not a medical device.

## Reproduce

**1. Data.** Download MIDOG++ (Aubreville et al., *Scientific Data* 2023) with the notebook of its [official repository](https://github.com/DeepMicroscopy/MIDOGpp), which places about 65 GB of images in `data/MIDOGpp/images/`:

```bash
git clone https://github.com/DeepMicroscopy/MIDOGpp data/MIDOGpp
# run data/MIDOGpp/Setup.ipynb
python scripts/prepare_data.py
```

`prepare_data.py` builds the tissue-tile index that training windows are drawn from and writes uncompressed copies of the 49 LZW-compressed images (about 4 GB). To keep the data elsewhere, set `KARYO_DATA` to the folder that contains `MIDOGpp/`.

**2. Train the CNN teacher, then Karyo-T**, for each left-out tumour type and seed:

```bash
python scripts/train.py --model cnn --held-out "canine lymphoma" --seed 0
python scripts/train.py --model karyo-t --held-out "canine lymphoma" --seed 0 \
    --teacher runs/cnn_canine-lymphoma_s0_best.pt
```

On an Apple M5 (24 GB) a CNN run takes about 6 hours and a Karyo-T run about 24. The left-out tumour type never touches training, normalisation, checkpoint choice or the threshold; the code checks this by case id. Each run writes its best checkpoint, a log, and a JSON with the validation and held-out test metrics to `runs/`.

**3. Evaluate a checkpoint** on the test regions of the tumour type it never saw:

```bash
python scripts/evaluate.py runs/karyo-t_canine-lymphoma_s0_best.pt
```

With the released weights, this prints the held-out F1 in the table above.

## Layout

```
src/karyo/
  nn/        Karyo-T (layers, rope, stem, vit, neck, heads), the CNN, EMA, distillation, models.load
  data/      MIDOG++ cases and split, training windows, augmentation, hard-negative mining
  eval/      matching at 7.5 µm, F1, FROC, AP; the checkpoint score
  inference.py   sliding-window detection over whole images
scripts/     prepare_data.py, train.py, evaluate.py, predict.py
tests/       mirrors src/; tests that need MIDOG++ are skipped without it
```

## Licence

Code and weights: Apache License 2.0 (see `LICENSE`). MIDOG++ is released under CC0; the weights were trained on it only.
