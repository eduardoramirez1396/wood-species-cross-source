# Results

Generated artifacts (not committed until experiments run):

- `classes.json` — genera kept after the taxonomic cross, with image counts per source.
- `metrics.csv` — one row per checkpoint: arch, family, norm, seed, top1_A, top1_B, top3_A, top3_B, macro_f1_A, macro_f1_B, delta_pp, ms_per_specimen_B.
- `checkpoints/*.pt`, `*.log.json`, `*.confusion.json` — ignored by git; archived on Zenodo with the release.
- `cd_diagram.png` — Nemenyi critical-difference diagram over Δ.

`woodcs report` rewrites Table 1 of the README from `metrics.csv`.
