import os, json, math, time, random
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from .datasets import PatchDataset, load_manifest
from .models import build, param_groups


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, device, opt=None, scaler=None):
    train = opt is not None
    model.train(train)
    loss_fn = nn.CrossEntropyLoss()
    ys, ps, tot = [], [], 0.0
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.set_grad_enabled(train), torch.autocast(device_type=device.type, enabled=scaler is not None):
            out = model(x); loss = loss_fn(out, y)
        if train:
            opt.zero_grad(set_to_none=True)
            if scaler: scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else: loss.backward(); opt.step()
        tot += loss.item() * len(y); ys += y.tolist(); ps += out.argmax(1).tolist()
    return tot / max(1, len(ys)), f1_score(ys, ps, average="macro")


def train(cfg, arch, norm_on, seed, out_dir="results/checkpoints"):
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_recs, classes = load_manifest(cfg["splits"]["manifest"], "train")
    va_recs, _ = load_manifest(cfg["splits"]["manifest"], "val")
    model, fam, inp = build(cfg, arch, len(classes))
    model.to(device)
    srcA = cfg["sources"]["A"]
    tr = PatchDataset(tr_recs, classes, cfg, srcA, norm_on, inp, True)
    va = PatchDataset(va_recs, classes, cfg, srcA, norm_on, inp, False)
    t = cfg["training"]
    ltr = DataLoader(tr, t["batch_size"], shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    lva = DataLoader(va, t["batch_size"], shuffle=False, num_workers=4, pin_memory=True)
    opt = torch.optim.AdamW(param_groups(model, t["lr_backbone"], t["lr_head"]), weight_decay=t["weight_decay"])
    steps = t["epochs"] * len(ltr); warm = t["warmup_epochs"] * len(ltr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.cuda.amp.GradScaler() if (t["amp"] and device.type == "cuda") else None
    tag = "%s_norm%s_seed%d" % (arch, "on" if norm_on else "off", seed)
    os.makedirs(out_dir, exist_ok=True)
    best, bad, log = -1.0, 0, []
    for ep in range(t["epochs"]):
        t0 = time.time()
        trl, trf = run_epoch(model, ltr, device, opt, scaler); sched.step()
        val, vaf = run_epoch(model, lva, device)
        log.append({"epoch": ep, "train_loss": trl, "train_f1": trf, "val_loss": val, "val_f1": vaf, "sec": time.time() - t0})
        print("%s ep%02d train f1 %.4f val f1 %.4f" % (tag, ep, trf, vaf))
        if vaf > best:
            best, bad = vaf, 0
            torch.save({"model": model.state_dict(), "arch": arch, "family": fam, "norm_on": norm_on, "seed": seed,
                        "classes": classes, "input": inp, "best_val_f1": best}, os.path.join(out_dir, tag + ".pt"))
        else:
            bad += 1
            if bad >= t["early_stopping"]["patience"]:
                break
    with open(os.path.join(out_dir, tag + ".log.json"), "w") as f:
        json.dump(log, f, indent=1)
    return best
