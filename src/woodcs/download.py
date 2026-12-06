import os, sys, zipfile, requests

FSDM_PAGE = "https://web.inf.ufpr.br/vri/databases/forest-species-database-macroscopic/"
TFS_DOI = "https://doi.org/10.17632/yzzcbyvgmh.3"
TFS_API = "https://data.mendeley.com/public-api/datasets/yzzcbyvgmh/files?folder_id=root&version=3"


def _get(url, dest, chunk=1 << 20):
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(dest, "wb") as f:
            for part in r.iter_content(chunk):
                f.write(part)
                done += len(part)
                if total:
                    sys.stdout.write("\r  %s %5.1f%%" % (os.path.basename(dest), 100 * done / total))
        sys.stdout.write("\n")


def download_tfs(out):
    root = os.path.join(out, "tfs")
    os.makedirs(root, exist_ok=True)
    meta = requests.get(TFS_API, timeout=60).json()
    with open(os.path.join(root, "FILES.json"), "w") as f:
        import json
        json.dump(meta, f, indent=2)
    for item in meta:
        name = item["filename"]
        url = item["content_details"]["download_url"]
        dest = os.path.join(root, name)
        if not os.path.exists(dest):
            _get(url, dest)
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(dest) as z:
                z.extractall(root)
    return root


def download_fsdm(out):
    root = os.path.join(out, "fsdm")
    os.makedirs(root, exist_ok=True)
    readme = os.path.join(root, "HOW_TO_DOWNLOAD.txt")
    with open(readme, "w") as f:
        f.write("FSD-M is distributed by the VRI laboratory (UFPR) from:\n  %s\n"
                "Download the macroscopic archive from that page, accept its terms, and extract it here so that\n"
                "each species folder sits directly under data/raw/fsdm/. Then run: woodcs taxonomy\n" % FSDM_PAGE)
    print("FSD-M: manual step required, see", readme)
    return root


def write_licenses(out):
    with open(os.path.join(out, "LICENSES.txt"), "w") as f:
        f.write("FSD-M: research use with citation, per %s\n" % FSDM_PAGE)
        f.write("Tropical Forest Species: license as displayed on %s at download time\n" % TFS_DOI)


def main(out="data/raw", source="all"):
    os.makedirs(out, exist_ok=True)
    if source in ("all", "A"):
        download_fsdm(out)
    if source in ("all", "B"):
        download_tfs(out)
    write_licenses(out)
