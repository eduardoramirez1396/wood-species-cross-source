import os, csv, json, time, glob
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, confusion_matrix
from .datasets import PatchDataset, load_manifest
from .models import build
from .taxonomy import load_map
from .splits import index_source


def specimen_votes(model, ds, device, bs=32):
    model.eval()
    probs = defaultdict(list)
    t0 = time.time()
    with torch.no_grad():
        for x, _, ri in DataLoader(ds, bs, shuffle=False, num_workers=4):
            p = torch.softmax(model(x.to(device)), 1).cpu().numpy()
            for pi, r in zip(p, ri.tolist()):
                probs[r].append(pi)
    sec = time.time() - t0
    spec = defaultdict(list)
    for ri, ps in probs.items():
        spec[ds.records[ri]["specimen"]] += ps
    y_true, y_pred, top3 = [], [], []
    cls = {c: i for i, c in enumerate(ds.cls)}
    for s, ps in spec.items():
        votes = np.bincount(np.argmax(ps, 1), minlength=len(cls))
        mean = np.mean(ps, 0)
        y_pred.append(int(votes.argmax()))
        top3.append(set(np.argsort(-mean)[:3].tolist()))
        genus = next(r["genus"] for r in ds.records if r["specimen"] == s)
        y_true.append(cls[genus])
    return np.array(y_true), np.array(y_pred), top3, 1000.0 * sec / max(1, len(spec))


def metrics(y_true, y_pred, top3):
    return {"top1": float((y_true == y_pred).mean()),
            "top3": float(np.mean([t in s for t, s in zip(y_true, top3)])),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            "confusion": confusion_matrix(y_true, y_pred).tolist()}


def evaluate_all(cfg, ckpt_dir="results/checkpoints", out_csv="results/metrics.csv"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gmap = load_map(cfg["taxonomy"]["map"])
    testA, classes = load_manifest(cfg["splits"]["manifest"], "testA")
    testB = [r for r in index_source(cfg["sources"]["B"]["root"], "B", gmap) if r["genus"] in classes]
    rows = []
    for path in sorted(glob.glob(os.path.join(ckpt_dir, "*.pt"))):
        ck = torch.load(path, map_location=device)
        model, fam, inp = build(cfg, ck["arch"], len(classes), pretrained=False)
        model.load_state_dict(ck["model"]); model.to(device)
        res = {}
        for cond, recs, src in (("same_source", testA, cfg["sources"]["A"]), ("different_source", testB, cfg["sources"]["B"])):
            ds = PatchDataset(recs, classes, cfg, src, ck["norm_on"], inp, False)
            yt, yp, t3, ms = specimen_votes(model, ds, device)
            m = metrics(yt, yp, t3); m["ms_per_specimen"] = ms; res[cond] = m
        row = {"arch": ck["arch"], "family": fam, "norm": "on" if ck["norm_on"] else "off", "seed": ck["seed"],
               "top1_A": res["same_source"]["top1"], "top1_B": res["different_source"]["top1"],
               "top3_A": res["same_source"]["top3"], "top3_B": res["different_source"]["top3"],
               "macro_f1_A": res["same_source"]["macro_f1"], "macro_f1_B": res["different_source"]["macro_f1"],
               "delta_pp": 100 * (res["same_source"]["top1"] - res["different_source"]["top1"]),
               "ms_per_specimen_B": res["different_source"]["ms_per_specimen"]}
        rows.append(row)
        with open(path.replace(".pt", ".confusion.json"), "w") as f:
            json.dump({k: v["confusion"] for k, v in res.items()}, f)
        print(row)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["arch"]); w.writeheader(); w.writerows(rows)
    return rows
