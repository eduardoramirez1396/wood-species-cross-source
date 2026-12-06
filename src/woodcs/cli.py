import argparse, yaml


def load_cfg(path):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser(prog="woodcs", description="Cross-source evaluation protocol for wood species identification")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download"); p.add_argument("--out", default="data/raw"); p.add_argument("--source", default="all", choices=["all", "A", "B"])
    p = sub.add_parser("taxonomy"); p.add_argument("--raw", default="data/raw"); p.add_argument("--out", default="data/taxonomy/genus_map.csv")
    p = sub.add_parser("splits"); p.add_argument("--config", default="configs/experiment.yaml"); p.add_argument("--seed", type=int, default=11)
    p = sub.add_parser("audit"); p.add_argument("--config", default="configs/experiment.yaml")
    p = sub.add_parser("train"); p.add_argument("--config", default="configs/experiment.yaml"); p.add_argument("--arch", required=True)
    p.add_argument("--norm", choices=["on", "off"], required=True); p.add_argument("--seed", type=int, required=True)
    p = sub.add_parser("evaluate"); p.add_argument("--config", default="configs/experiment.yaml")
    p = sub.add_parser("stats"); p.add_argument("--metrics", default="results/metrics.csv"); p.add_argument("--alpha", type=float, default=0.05)
    p = sub.add_parser("report"); p.add_argument("--metrics", default="results/metrics.csv")
    p = sub.add_parser("app"); p.add_argument("action", choices=["predict"]); p.add_argument("--image", required=True)
    p.add_argument("--declared", required=True); p.add_argument("--checkpoint", default=None); p.add_argument("--config", default="configs/experiment.yaml")
    a = ap.parse_args()
    if a.cmd == "download":
        from . import download; download.main(a.out, a.source)
    elif a.cmd == "taxonomy":
        from .taxonomy import cross; cross(a.raw, a.out)
    elif a.cmd == "splits":
        from .splits import make; make(load_cfg(a.config), seed=a.seed)
    elif a.cmd == "audit":
        from .splits import audit; audit(load_cfg(a.config))
    elif a.cmd == "train":
        from .train import train; train(load_cfg(a.config), a.arch, a.norm == "on", a.seed)
    elif a.cmd == "evaluate":
        from .evaluate import evaluate_all; evaluate_all(load_cfg(a.config))
    elif a.cmd == "stats":
        from .stats import run; run(a.metrics, a.alpha)
    elif a.cmd == "report":
        from .report import update_readme; update_readme(a.metrics)
    elif a.cmd == "app":
        from .app.screening import predict; predict(load_cfg(a.config), a.image, a.declared, a.checkpoint)


if __name__ == "__main__":
    main()
