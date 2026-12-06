import math
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import studentized_range


def friedman_ranks(table):
    ranks = table.rank(axis=1, ascending=True)
    n, k = table.shape
    r = ranks.mean(0)
    chi2 = 12 * n / (k * (k + 1)) * (np.sum(r ** 2) - k * (k + 1) ** 2 / 4)
    ff = (n - 1) * chi2 / (n * (k - 1) - chi2)
    p = 1 - stats.f.cdf(ff, k - 1, (k - 1) * (n - 1))
    return r, chi2, ff, p


def nemenyi_cd(k, n, alpha=0.05):
    q = studentized_range.ppf(1 - alpha, k, np.inf) / math.sqrt(2)
    return q * math.sqrt(k * (k + 1) / (6 * n))


def cd_diagram(avg_ranks, cd, path, title="Degradation Δ (lower is better)"):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(avg_ranks.index); r = avg_ranks.values; k = len(names)
    fig, ax = plt.subplots(figsize=(8, 2.2 + 0.35 * k))
    ax.set_xlim(0.5, k + 0.5); ax.set_ylim(0, k + 2); ax.axis("off")
    ax.plot([1, k], [k + 1.2, k + 1.2], "k-"); ax.plot([1, 1 + cd], [k + 1.7, k + 1.7], "k-", lw=3)
    ax.text(1 + cd / 2, k + 1.85, "CD = %.2f" % cd, ha="center", fontsize=9)
    for t in range(1, k + 1):
        ax.plot([t, t], [k + 1.1, k + 1.3], "k-"); ax.text(t, k + 1.4, str(t), ha="center", fontsize=8)
    order = np.argsort(r)
    for i, idx in enumerate(order):
        y = k - i
        ax.plot([r[idx], r[idx]], [k + 1.2, y], "k-", lw=0.8); ax.text(r[idx], y - 0.15, "%s (%.2f)" % (names[idx], r[idx]), ha="center", fontsize=8)
    groups = []
    for i in range(k):
        j = i
        while j + 1 < k and r[order[j + 1]] - r[order[i]] <= cd:
            j += 1
        if j > i and not any(gi <= i and gj >= j for gi, gj in groups):
            groups.append((i, j))
    for gi, gj in groups:
        ax.plot([r[order[gi]] - 0.05, r[order[gj]] + 0.05], [k + 0.9, k + 0.9], "k-", lw=3)
    ax.set_title(title, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def run(metrics_csv, alpha=0.05, out_png="results/cd_diagram.png", by="norm"):
    df = pd.read_csv(metrics_csv)
    df["block"] = df[by].astype(str) + "_s" + df["seed"].astype(str)
    table = df.pivot_table(index="block", columns="arch", values="delta_pp")
    r, chi2, ff, p = friedman_ranks(table)
    cd = nemenyi_cd(table.shape[1], table.shape[0], alpha)
    fam = df.groupby("family")["delta_pp"].agg(["mean", "std", "count"])
    print("Friedman chi2=%.3f  F_F=%.3f  p=%.4f  (n=%d blocks, k=%d archs)" % (chi2, ff, p, *table.shape))
    print("average ranks:\n", r.sort_values()); print("Nemenyi CD=%.3f" % cd); print("per family:\n", fam)
    cd_diagram(r, cd, out_png)
    return {"chi2": chi2, "F_F": ff, "p": p, "cd": cd, "ranks": r.to_dict(), "family": fam.to_dict()}
