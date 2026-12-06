import os, re, json, hashlib, random
from collections import defaultdict
from .taxonomy import IMG_EXT, load_map


def specimen_id(source, label, filename):
    stem = os.path.splitext(filename)[0]
    if source == "A":
        m = re.match(r"^(.*?)[_\-]?\d+$", stem)
        return "%s/%s" % (label, m.group(1) if m else stem)
    m = re.match(r"^(.*?)(?:[_\-]\d+)?$", stem)
    return "%s/%s" % (label, m.group(1) if m else stem)


def index_source(raw_root, source, gmap):
    recs = []
    for label in sorted(os.listdir(raw_root)):
        d = os.path.join(raw_root, label)
        if not os.path.isdir(d) or (source, label) not in gmap:
            continue
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith(IMG_EXT):
                recs.append({"source": source, "path": os.path.join(d, fn), "label": label,
                             "genus": gmap[(source, label)], "specimen": specimen_id(source, label, fn)})
    return recs


def grouped_split(recs, fractions, seed, stratify="genus"):
    rng = random.Random(seed)
    by_class = defaultdict(set)
    for r in recs:
        by_class[r[stratify]].add(r["specimen"])
    assign = {}
    names = list(fractions)
    for cls, specs in by_class.items():
        specs = sorted(specs)
        rng.shuffle(specs)
        n = len(specs)
        cuts = [int(round(sum(fractions[k] for k in names[:i + 1]) * n)) for i in range(len(names))]
        start = 0
        for name, end in zip(names, cuts):
            for s in specs[start:end]:
                assign[s] = name
            start = end
        if n and cuts[-1] < n:
            for s in specs[cuts[-1]:]:
                assign[s] = names[-1]
    return assign


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make(cfg, raw="data/raw", seed=11):
    gmap = load_map(cfg["taxonomy"]["map"])
    recs = index_source(cfg["sources"]["A"]["root"], "A", gmap)
    fr = {"train": cfg["splits"]["train"], "val": cfg["splits"]["val"], "testA": cfg["splits"]["testA"]}
    assign = grouped_split(recs, fr, seed, cfg["splits"]["stratify"])
    manifest = {"name": cfg["name"], "seed": seed, "unit": "specimen", "source_A_only": True,
                "classes": sorted({r["genus"] for r in recs}),
                "specimens": assign,
                "images": [{"path": r["path"], "genus": r["genus"], "specimen": r["specimen"], "split": assign[r["specimen"]]} for r in recs]}
    out = cfg["splits"]["manifest"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    digest = sha256_file(out)
    with open(out.replace(".json", ".sha256"), "w") as f:
        f.write(digest + "  " + os.path.basename(out) + "\n")
    counts = defaultdict(int)
    for s in assign.values():
        counts[s] += 1
    print("specimens per split:", dict(counts), "| sha256:", digest)
    return manifest, digest


def audit(cfg):
    out = cfg["splits"]["manifest"]
    with open(out) as f:
        m = json.load(f)
    with open(out.replace(".json", ".sha256")) as f:
        recorded = f.read().split()[0]
    assert sha256_file(out) == recorded, "manifest hash mismatch: the manifest changed after the gate"
    seen = defaultdict(set)
    for r in m["images"]:
        seen[r["specimen"]].add(r["split"])
    leaks = [s for s, parts in seen.items() if len(parts) > 1]
    assert not leaks, "specimen in more than one partition: %s" % leaks[:5]
    assert all(r["path"].startswith(cfg["sources"]["A"]["root"]) for r in m["images"]), "source B path inside manifest"
    print("audit ok: %d specimens, %d images, no overlap, hash verified" % (len(seen), len(m["images"])))
    return True
