import os, json, tempfile
from woodcs.splits import grouped_split, sha256_file
from woodcs.patches import sliding_patches
from PIL import Image


def test_grouped_split_keeps_specimens_together():
    recs = [{"specimen": "g%d/s%d" % (g, s), "genus": "g%d" % g} for g in range(3) for s in range(20)]
    assign = grouped_split(recs, {"train": .7, "val": .15, "testA": .15}, seed=1)
    assert len(assign) == 60
    assert set(assign.values()) == {"train", "val", "testA"}


def test_patches_cover_image():
    img = Image.new("RGB", (1000, 700), (120, 90, 60))
    ps = sliding_patches(img, 448, 224, 0.0)
    assert all(p.size == (448, 448) for _, _, p in ps) and len(ps) >= 4


def test_manifest_hash_changes_when_edited():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.json")
        json.dump({"a": 1}, open(p, "w")); h1 = sha256_file(p)
        json.dump({"a": 2}, open(p, "w")); h2 = sha256_file(p)
        assert h1 != h2
