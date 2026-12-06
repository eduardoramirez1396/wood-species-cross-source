import glob, json, time
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
from ..models import build
from ..normalize import normalize_resolution
from ..patches import sliding_patches

REFER, MATCH, MISMATCH = "REFER_TO_ANATOMIST", "MATCH", "MISMATCH"


def _genus(name):
    return name.strip().split()[0].capitalize()


def predict(cfg, image, declared, checkpoint=None, pixels_per_mm=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck_path = checkpoint or sorted(glob.glob("results/checkpoints/*.pt"))[-1]
    ck = torch.load(ck_path, map_location=device)
    model, fam, inp = build(cfg, ck["arch"], len(ck["classes"]), pretrained=False)
    model.load_state_dict(ck["model"]); model.to(device).eval()
    pre = cfg["preprocessing"]
    target = pre["normalization"]["on" if ck["norm_on"] else "off"]["target_pixels_per_mm"]
    tf = T.Compose([T.Resize((inp, inp)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    t0 = time.time()
    img = normalize_resolution(Image.open(image).convert("RGB"), pixels_per_mm, target)
    patches = [tf(p) for _, _, p in sliding_patches(img, pre["patch"]["size"], pre["patch"]["stride"], pre["patch"]["min_tissue_fraction"])]
    with torch.no_grad():
        probs = torch.softmax(model(torch.stack(patches).to(device)), 1).cpu().numpy()
    votes = np.bincount(probs.argmax(1), minlength=len(ck["classes"]))
    top = int(votes.argmax()); conf = float(votes[top] / votes.sum())
    ranking = [(ck["classes"][i], float(probs.mean(0)[i])) for i in np.argsort(-probs.mean(0))[:3]]
    pred = ck["classes"][top]
    thr = cfg["thresholds"]["confidence_refer_below"]
    if conf < thr:
        status = REFER
    elif pred == _genus(declared):
        status = MATCH
    else:
        status = MISMATCH
    out = {"image": image, "declared": declared, "declared_genus": _genus(declared), "predicted_genus": pred,
           "vote_confidence": round(conf, 3), "patches": len(patches), "top3": ranking, "status": status,
           "ms": round(1000 * (time.time() - t0)), "model": ck["arch"], "note": "screening only; does not replace the anatomist's report"}
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out
