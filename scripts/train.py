"""Train Karyo-T, or the CNN it is distilled from, leaving one MIDOG++ tumour type out.

    python scripts/train.py --model cnn --held-out "canine lymphoma" --seed 0
    python scripts/train.py --model karyo-t --held-out "canine lymphoma" --seed 0 \
        --teacher runs/cnn_canine-lymphoma_s0_best.pt

The held-out tumour never touches training, normalisation, checkpoint choice or the
threshold: the model trains on the CSV "train" cases of the other six tumours, 20% of each
tumour's cases (by case) are validation, and the held-out tumour's "test" cases are scored
once, after training, at the threshold chosen on validation.

Recipes (the paper's): Karyo-T, 512 px windows, 200 epochs of 5,000, AdamW 3e-4, mined false
positives from epoch 20 (every 10 epochs), EMA 0.999 of the weights, output distillation
from the CNN (weight 0.5). CNN: 384 px windows, 60 epochs of 5,000, AdamW 1e-3. Every 5
epochs the evaluated weights (the EMA's for Karyo-T) run over every validation region; the
threshold that maximises pooled validation F1 is picked, and the checkpoint with the best
gate score (0.6 F1 + 0.3 FROC-AUC + 0.1 AP, each averaged over the six training tumours) is
kept with that threshold. Writes, under --out:

    <run>.json             configuration, history, and the best checkpoint's val and test metrics
    <run>.log              one line per epoch and per validation
    <run>_best.pt          weights + normalisation + threshold (karyo.nn.models.load)
"""

import argparse
import contextlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from karyo.data import detection, sampling, tiles
from karyo.data.augment import augment, dihedral_points
from karyo.eval import metrics
from karyo.eval.gate import gate_score
from karyo.inference import infer, normalise
from karyo.nn import distill, models
from karyo.nn.ema import EMA
from karyo.nn.heads import focal_loss, offset_loss, render_targets

RECIPES = {
    "karyo-t": {"window": 512, "epochs": 200, "lr": 3e-4, "mine": True, "ema": 0.999, "kd": 0.5},
    "cnn": {"window": 384, "epochs": 60, "lr": 1e-3, "mine": False, "ema": None, "kd": 0.0},
}
WINDOWS_PER_EPOCH, BATCH, WEIGHT_DECAY, WARMUP_EPOCHS = 5000, 32, 0.05, 3
MINE_START, MINE_EVERY, VAL_EVERY, INFER_WINDOW = 20, 10, 5, 512


def channel_stats(windows, device, workers, n=512):
    """Per-channel mean and std of [0, 1] RGB, (1, 3, 1, 1), over n training windows."""
    sub = torch.utils.data.Subset(windows, range(n))
    s, s2, count = torch.zeros(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64), 0
    for x, _ in torch.utils.data.DataLoader(sub, batch_size=64, num_workers=workers,
                                            collate_fn=detection.collate):
        x = x.double() / 255
        s += x.sum((0, 1, 2))
        s2 += (x ** 2).sum((0, 1, 2))
        count += x[..., 0].numel()
    mean = s / count
    std = (s2 / count - mean ** 2).sqrt()
    return mean.float().view(1, 3, 1, 1).to(device), std.float().view(1, 3, 1, 1).to(device)


def load_teacher(path, held_out, device):
    """(CNN teacher in eval mode without gradients, mean, std). It must have left out the
    same tumour, or the held-out scores leak through it."""
    teacher, ck = models.load(path, device)
    assert ck["arch"] == "cnn", f"the teacher is a {ck['arch']!r}, not the CNN"
    assert ck["held_out"] == held_out, f"teacher held out {ck['held_out']!r}"
    return teacher.requires_grad_(False), ck["mean"].to(device), ck["std"].to(device)


def score(preds, split, t=None):
    """metrics.evaluate on one split (split: {"gts", "radius", "domains"})."""
    return metrics.evaluate(preds, split["gts"], split["radius"], split["domains"], t=t)


def brief(r):
    """The headline numbers of a metrics.evaluate result, without sweep and cases."""
    return {k: v for k, v in r.items() if k not in ("sweep", "cases")}


def default_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", choices=sorted(RECIPES), default="karyo-t")
    ap.add_argument("--held-out", default="canine lymphoma", help="tumour type left out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--teacher", default="", help="CNN checkpoint of the same fold (Karyo-T only)")
    ap.add_argument("--epochs", type=int, default=None, help="override the recipe (smoke runs)")
    ap.add_argument("--windows-per-epoch", type=int, default=WINDOWS_PER_EPOCH)
    ap.add_argument("--max-cases", type=int, default=0, help="smoke runs: val/test cases kept")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out", default="runs")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    r = RECIPES[args.model]
    window, lr = r["window"], r["lr"]
    epochs = args.epochs or r["epochs"]
    assert bool(args.teacher) == bool(r["kd"]), "Karyo-T needs --teacher; the CNN takes none"
    device = torch.device(args.device)
    name = f"{args.model}_{args.held_out.replace(' ', '-')}_s{args.seed}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / f"{name}.log"
    log.write_text("")

    def emit(line, terminal=True):
        with open(log, "a") as f:
            f.write(line + "\n")
        if terminal:
            tqdm.write(line)

    cases, ids = detection.fold(args.held_out)
    if args.max_cases:
        ids["val"] = ids["val"][::len(ids["val"]) // args.max_cases][:args.max_cases]
        ids["test"] = ids["test"][:args.max_cases]
    # By case id: nothing that trains, normalises or chooses sees the held-out tumour
    for split in ("train", "val"):
        tiles.assert_no_leak(np.array(ids[split]), cases, args.held_out)
        detection.assert_excluded(ids[split], cases, {args.held_out})
    gts = detection.mitoses(ids["val"] + ids["test"])
    data = {split: {"gts": {c: gts[c] for c in ids[split]},
                    "radius": {c: metrics.RADIUS_UM / detection.microns_per_pixel(c) for c in ids[split]},
                    "domains": {c: cases[c]["tumor"] for c in ids[split]}}
            for split in ("val", "test")}

    per_epoch = args.windows_per_epoch // BATCH
    total = epochs * per_epoch

    def batches(mined=None, start=0):
        """An iterator over the run's training batches from step `start` on."""
        windows = detection.Windows(ids["train"], cases, args.held_out, size=window,
                                    length=total * BATCH, seed=args.seed, mined=mined)
        sub = torch.utils.data.Subset(windows, range(start * BATCH, len(windows)))
        return iter(torch.utils.data.DataLoader(sub, batch_size=BATCH, num_workers=args.workers,
                                                collate_fn=detection.collate, prefetch_factor=4))

    mean, std = channel_stats(detection.Windows(ids["train"], cases, args.held_out, size=window,
                                                length=512, seed=10_000), device, args.workers)
    torch.manual_seed(args.seed)  # the CNN's heads use the global RNG
    model = models.cnn(seed=args.seed) if args.model == "cnn" else \
        models.karyo_t(seed=args.seed, img_size=window)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    torch._dynamo.config.recompile_limit = 16  # train and eval shapes, and the teacher
    step_model = model if args.no_compile else torch.compile(model, dynamic=False)
    teacher = None
    if args.teacher:
        teacher, t_mean, t_std = load_teacher(args.teacher, args.held_out, device)
        teacher_step = teacher if args.no_compile else torch.compile(teacher, dynamic=False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY)
    ema = EMA(model, r["ema"]) if r["ema"] is not None else None

    def evaluated():
        """The weights that are evaluated, saved and mined with: the EMA's, if any."""
        return ema.applied(model) if ema else contextlib.nullcontext(model)

    warm = WARMUP_EPOCHS * per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / warm if warm else 1.0, 0.5 * (1 + math.cos(math.pi * s / total))))
    stride = model.stride
    grid = (window // stride, window // stride)
    emit(f"{args.model} ({n_params:,} params), held out {args.held_out!r}, seed {args.seed}: "
         f"{len(ids['train'])}/{len(ids['val'])}/{len(ids['test'])} cases, {epochs} epochs of "
         f"{per_epoch} steps x {BATCH} windows of {window} px, lr {lr:g}, {device.type}")
    emit(f"normalisation (training windows): mean {mean.flatten().tolist()} std {std.flatten().tolist()}")

    torch.manual_seed(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    it = batches()
    t_start, history, best = time.perf_counter(), [], None
    train_mf = detection.mitoses(ids["train"]) if r["mine"] else None
    bar = tqdm(total=total, unit="step", dynamic_ncols=True)
    for epoch in range(1, epochs + 1):
        model.train()
        bar.set_description(f"epoch {epoch}/{epochs}")
        t0 = time.perf_counter()
        losses = []
        for _ in range(per_epoch):
            x, pts = next(it)
            ks = torch.randint(0, 8, (len(x),), generator=g)
            pts = [dihedral_points(p, int(k), window) for p, k in zip(pts, ks)]
            heat_t, off_t, mask = (t.to(device) for t in render_targets(pts, grid, stride))
            x = augment(normalise(x, device, None, None), g, ks=ks)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                heat, off = step_model((x - mean) / std)
            l_hm, l_off = focal_loss(heat, heat_t), offset_loss(off, off_t, mask)
            loss = l_hm + l_off
            l_kd = torch.zeros((), device=device)
            if teacher is not None:
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
                    t_heat, _ = teacher_step((x - t_mean) / t_std)
                l_kd = distill.output_loss(heat, t_heat, (heat_t == 1).sum().clamp_min(1))
                loss = loss + r["kd"] * l_kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(model)
            losses.append(torch.stack([l_hm.detach(), l_off.detach(), l_kd.detach()]))
            bar.update()
        l_hm, l_off, l_kd = torch.stack(losses).mean(0).tolist()
        h = {"epoch": epoch, "lr": sched.get_last_lr()[-1], "time_s": time.perf_counter() - t0,
             "train_loss": l_hm + l_off, "heatmap_loss": l_hm, "offset_loss": l_off, "kd_loss": l_kd}
        emit(f"epoch {epoch:>3}  train  loss {l_hm + l_off:.4f} (heatmap {l_hm:.4f} offset {l_off:.4f}"
             f" kd {l_kd:.4f})  {h['time_s']:.1f} s", terminal=False)
        bar.set_postfix(loss=f"{l_hm + l_off:.4f}")
        if r["mine"] and epoch >= MINE_START and (epoch - MINE_START) % MINE_EVERY == 0 and epoch < epochs:
            # The model's own false positives on the training regions become a fourth bucket
            with evaluated():
                train_preds = infer(step_model, ids["train"], device, mean, std, INFER_WINDOW,
                                    floor=sampling.MIN_SCORE)
            mined = sampling.hard_negatives(train_preds, train_mf, ids["train"])
            del it
            it = batches(mined, start=epoch * per_epoch)
            h["mined"] = sum(len(m) for m in mined.values())
            emit(f"epoch {epoch:>3}  mined  {h['mined']} false positives > {sampling.MIN_SCORE}",
                 terminal=False)
        if epoch % VAL_EVERY == 0 or epoch == epochs:
            with evaluated():
                ckpt = {"model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "arch": args.model, "mean": mean.cpu(), "std": std.cpu(),
                        "held_out": args.held_out, "seed": args.seed, "epoch": epoch}
                val_preds = infer(step_model, ids["val"], device, mean, std, INFER_WINDOW)
            val = score(val_preds, data["val"])
            gscore, means = gate_score(metrics.gate_inputs(val))
            h |= {"val": brief(val), "gate": {"score": gscore, "threshold": val["threshold"], **means}}
            if best is None or gscore > best["gate"]["score"]:
                best = h
                torch.save(ckpt | {"threshold": val["threshold"], "gate": gscore}, out / f"{name}_best.pt")
            emit(f"epoch {epoch:>3}  val    F1 {val['f1']:.3f} @ t {val['threshold']:.2f}  FROC "
                 f"{val['froc_auc']:.3f}  AP {val['ap']:.3f}  |  gate {gscore:.4f}"
                 f"{'  *best' if best is h else ''}", terminal=False)
        history.append(h)
    bar.close()

    # The best checkpoint, at its validation threshold, on the held-out tumour: once
    best_model, ck = models.load(out / f"{name}_best.pt", device)
    best_model = best_model if args.no_compile else torch.compile(best_model, dynamic=False)
    test = score(infer(best_model, ids["test"], device, mean, std, INFER_WINDOW), data["test"],
                 t=ck["threshold"])
    result = {"args": vars(args), "recipe": r, "params": n_params, "run": name,
              "platform": {"device": device.type, "system": platform.platform(), "torch": torch.__version__},
              "cases": {k: len(v) for k, v in ids.items()}, "train_time_s": time.perf_counter() - t_start,
              "history": history, "best": {"epoch": best["epoch"], "gate": best["gate"],
                                           "val": best["val"], "test": brief(test)}}
    emit(f"best (epoch {best['epoch']})  val F1 {best['val']['f1']:.3f} @ t {ck['threshold']:.2f}  |  "
         f"held-out test F1 {test['f1']:.3f} (P {test['precision']:.3f} R {test['recall']:.3f})  AP {test['ap']:.3f}")
    (out / f"{name}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
