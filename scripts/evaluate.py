"""Score a checkpoint on the MIDOG++ test regions of the tumour type it never saw.

    python scripts/evaluate.py weights/karyo-t_canine-lymphoma.pt

Detections at the checkpoint's own threshold (chosen on training-domain validation),
matched to the annotated mitoses within 7.5 µm. Prints micro F1, precision, recall, AP and
the mitotic count error per region. --split val scores the validation regions instead.
The model is compiled, as in training: eager bf16 kernels round differently and can move a
few detections across the threshold (about 0.003 F1). --no-compile skips it.
"""

import argparse

import torch

from karyo.data import detection
from karyo.eval import metrics
from karyo.inference import infer
from karyo.nn import models


def default_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("weights")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--no-compile", action="store_true")
    a = ap.parse_args()
    device = torch.device(a.device)
    model, ck = models.load(a.weights, device)
    cases, ids = detection.fold(ck["held_out"])
    ids = ids[a.split]
    gts = detection.mitoses(ids)
    radius = {c: metrics.RADIUS_UM / detection.microns_per_pixel(c) for c in ids}
    run = model if a.no_compile else torch.compile(model, dynamic=False)
    preds = infer(run, ids, device, ck["mean"].to(device), ck["std"].to(device))
    r = metrics.evaluate(preds, gts, radius, {c: cases[c]["tumor"] for c in ids}, t=ck["threshold"])
    print(f"{ck['arch']} trained without {ck['held_out']!r}, {a.split} split: {len(ids)} regions, "
          f"{r['tp'] + r['fn']} mitoses, threshold {ck['threshold']:.2f}")
    print(f"  F1 {r['f1']:.3f}  precision {r['precision']:.3f}  recall {r['recall']:.3f}  "
          f"AP {r['ap']:.3f}  count error {r['count_error']:.1f} per region")
    for c, (tp, fp, fn) in r["cases"].items():
        print(f"  region {c:>3} ({cases[c]['tumor']}): {tp + fp:>4} detected, {tp + fn:>4} annotated, "
              f"F1 {metrics.f1_score(tp, fp, fn):.3f}")


if __name__ == "__main__":
    main()
