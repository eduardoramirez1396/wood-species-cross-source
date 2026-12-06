# Cross-Source Evaluation of Convolutional and Attention Architectures for Macroscopic Wood Species Identification at Forest Checkpoints

**Master's thesis project — Artificial Intelligence, Universidad Nacional Mayor de San Marcos (UNMSM), Lima, Peru**
Author: Eduardo Anthony Ramirez Benavides · Course: Seminario de Investigación I · Advisor: Dr. Luis Antonio Bravo Roldán

> Status: **project stage**. The evaluation protocol, code and configuration are frozen in this repository; experiments have not been run yet. Result tables are intentionally empty and will be filled from `results/` without manual editing.

## Table of Contents

- [Overview](#overview)
- [Contributions](#contributions)
- [Pipeline Architecture](#pipeline-architecture)
- [Datasets](#datasets)
- [Cross-Source Evaluation Protocol](#cross-source-evaluation-protocol)
- [Main Results](#main-results)
- [Experimental Setup](#experimental-setup)
- [Installation](#installation)
- [Usage](#usage)
- [Repository Structure](#repository-structure)
- [Ethics and Data Governance](#ethics-and-data-governance)
- [License](#license)
- [Citation](#citation)

## Overview

In Peru, the Forest Transport Guide (*Guía de Transporte Forestal*) is a sworn declaration issued by the holder of the harvesting title. Forest checkpoints verify documents and volume, but not the wood itself: checking that the transported timber is the declared species requires reading its anatomy, and no wood anatomist is permanently available at the 36 operational strategic checkpoints. Species substitution is therefore a known laundering route for illegally sourced timber.

Computer vision already identifies wood species from macroscopic images of the transverse surface with accuracies above 97 % under laboratory conditions. The same model, evaluated on specimens from a xylarium that did not contribute training images, drops to 86.5 % top-1 (Ravindran et al., 2021). That drop is the condition of use at a checkpoint — a different camera, a different operator, specimens of different origin — and it has been reported but never studied as a research object.

This project asks one question: **does the architecture family (convolutional vs. attention) condition the loss of accuracy when the image source changes?** It answers it with a cross-source evaluation protocol in which one public dataset is reserved entirely for testing and all patches of a physical specimen stay in one partition.

## Contributions

1. **Cross-source evaluation protocol** with specimen-grouped partitions, a fully held-out capture source and a SHA-256 manifest frozen before the held-out source is opened (`src/woodcs/splits.py`).
2. **Factorial comparison of 24 configurations**: 6 architectures (ResNet50, EfficientNetV2, DenseNet201 · ViT-B/16, Swin-T, DeiT-B) × 2 resolution normalizations × 2 source conditions, 3 seeds each, under identical training rules (`configs/experiment.yaml`).
3. **Degradation curve per architecture family**: Δ = top-1(same source) − top-1(different source), contrasted with the Friedman test and Nemenyi post-hoc with a critical-difference diagram (`src/woodcs/stats.py`).
4. **Checkpoint screening application**: contrasts the predicted species against the species declared in the transport guide and refers low-confidence cases to a specialist; it flags, it does not sanction (`src/woodcs/app/`).

All materials for reproducibility — download scripts, taxonomic cross, partition manifests, frozen hyperparameters, declared success thresholds — live in this repository. Images are **not** redistributed; see [Datasets](#datasets).

## Pipeline Architecture

```
                      IMAGE ACQUISITION
   Macroscopic photograph of the transverse surface (10–20×)
                              │
                              ▼
   ┌──────────────── PREPROCESSING ─────────────────┐
   │ Resolution normalization (1 mm = fixed pixels) │  factor N: with / without
   │ Sliding-window patches 448 × 448, stride 224   │
   └────────────────────────┬───────────────────────┘
                            ▼
   ┌──────────────── CLASSIFICATION ────────────────┐
   │ Convolutional family  │ Attention family       │  factor A: 6 architectures
   │ ResNet50              │ ViT-B/16               │  ImageNet pre-training,
   │ EfficientNetV2-S      │ Swin-T                 │  full fine-tuning,
   │ DenseNet201           │ DeiT-B                 │  identical schedule
   └────────────────────────┬───────────────────────┘
                            ▼
   Patch-level softmax → majority vote per physical specimen
                            │
                            ▼
   ┌──────────────── EVALUATION ────────────────────┐
   │ Source condition S: same source (test A)       │  factor S
   │                     different source (test B)  │
   │ top-1, top-3, macro-F1, confusion, Δ, latency  │
   │ Friedman + Nemenyi over 6 architectures        │
   └────────────────────────┬───────────────────────┘
                            ▼
   ┌──────────── CHECKPOINT APPLICATION ────────────┐
   │ Predicted species vs. declared species (GTF)   │
   │ match → record · mismatch / low confidence →   │
   │ refer to wood anatomist                        │
   └────────────────────────────────────────────────┘
```

![Pipeline](docs/figures/pipeline.png)

## Datasets

Two public datasets captured by different institutions, with different instruments, operators and specimen origin. This difference is what builds the *different source* condition without collecting new data.

| Dataset | Role | Images | Species | Capture | Origin | Access |
|---|---|---|---|---|---|---|
| **FSD-M** — Forest Species Database, Macroscopic (Filho et al., 2014) | Training · validation · test A | 2 942 | 41 | Digital camera, ~1 cm from the sample, laboratory | Universidade Federal do Paraná, Brazil | https://web.inf.ufpr.br/vri/databases/forest-species-database-macroscopic/ |
| **Tropical Forest Species** (Cano Saenz et al., 2022) | **Test B — held out entirely** | 10 792 | 11 | Digital loupe in timber warehouses, Colombian Ministry of Environment capture protocol | Colombia | https://doi.org/10.17632/yzzcbyvgmh.3 |

Classes are the genera shared by both datasets after a taxonomic cross (`src/woodcs/taxonomy.py`, output in `data/taxonomy/genus_map.csv`). Species without a counterpart are discarded. The exact class count is a result of that cross and is reported, not assumed.

Each dataset is documented with a datasheet (`data/README.md`) following Gebru et al. (2021). Images stay on their original hosts; `woodcs download` fetches them to `data/raw/` under each dataset's license.

## Cross-Source Evaluation Protocol

![Protocol](docs/figures/cross_source_protocol.png)

| Step | Rule |
|---|---|
| Unit of analysis | The **physical specimen**. Every patch of a specimen belongs to exactly one partition. |
| Source A (FSD-M) | Grouped split by specimen: train 70 % · validation 15 % · test A 15 %, stratified by genus. |
| Source B (Tropical Forest Species) | 100 % test. No image, patch or statistic from source B touches training, model selection or threshold setting. |
| Leakage control | `woodcs splits` writes `data/splits/manifest.json` and its SHA-256 (`manifest.sha256`). The hash is committed **before** source B is opened. A leakage audit asserts zero specimen overlap. |
| Gate | Partitions, hyperparameters and thresholds are frozen at the gate; `configs/experiment.yaml` is the frozen record. |
| Response variable | Δ = top-1(test A) − top-1(test B), in percentage points, per configuration and seed. |
| Hypothesis test | Friedman on average ranks (Iman–Davenport correction), Nemenyi post-hoc, α = 0.05, critical-difference diagram (Demšar, 2006). |

Declared success thresholds (set before any experiment): top-1 ≥ 90 % and top-3 ≥ 95 % on test B, macro-F1 ≥ 0.85, inference ≤ 2 s per specimen on checkpoint hardware, Δ ≤ 5 percentage points for the selected configuration.

## Main Results

Not yet available. The tables below are generated by `woodcs report` from `results/metrics.csv` and must not be edited by hand.

**Table 1 — Accuracy per configuration (mean ± sd over 3 seeds)**

| Architecture | Family | Norm. | top-1 A | top-1 B | Δ (pp) | top-3 B | macro-F1 B | ms/specimen |
|---|---|---|---|---|---|---|---|---|
| ResNet50 | CNN | with | — | — | — | — | — | — |
| ResNet50 | CNN | without | — | — | — | — | — | — |
| EfficientNetV2-S | CNN | with | — | — | — | — | — | — |
| EfficientNetV2-S | CNN | without | — | — | — | — | — | — |
| DenseNet201 | CNN | with | — | — | — | — | — | — |
| DenseNet201 | CNN | without | — | — | — | — | — | — |
| ViT-B/16 | Attention | with | — | — | — | — | — | — |
| ViT-B/16 | Attention | without | — | — | — | — | — | — |
| Swin-T | Attention | with | — | — | — | — | — | — |
| Swin-T | Attention | without | — | — | — | — | — | — |
| DeiT-B | Attention | with | — | — | — | — | — | — |
| DeiT-B | Attention | without | — | — | — | — | — | — |

**Table 2 — Friedman / Nemenyi over Δ** — pending. **Figure — Critical-difference diagram** — pending.

## Experimental Setup

| Item | Value (frozen) |
|---|---|
| Framework | PyTorch ≥ 2.2, `timm` ≥ 0.9 |
| Pre-training | ImageNet-1k weights from `timm`; full fine-tuning for all six architectures |
| Input | 448 × 448 patches; 224 × 224 resize for ViT/DeiT, native for Swin-T |
| Optimizer | AdamW, lr 1e-4 (backbone) / 1e-3 (head), cosine schedule, 5 warm-up epochs |
| Epochs | 40, early stopping on validation macro-F1 (patience 8) |
| Batch | 32 · mixed precision |
| Augmentation | flips, 90° rotations, mild color jitter; **no** scale augmentation when normalization is on |
| Seeds | 11, 22, 33 |
| Hardware target | single GPU ≥ 16 GB; inference benchmark on CPU of checkpoint tablet class |

## Installation

```bash
git clone https://github.com/eduardoramirez1396/wood-species-cross-source.git
cd wood-species-cross-source
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Usage

```bash
woodcs download --out data/raw                 # fetch FSD-M and Tropical Forest Species
woodcs taxonomy --raw data/raw --out data/taxonomy/genus_map.csv
woodcs splits   --config configs/experiment.yaml   # grouped split + manifest + sha256 (source A only)
woodcs train    --config configs/experiment.yaml --arch resnet50 --norm on --seed 11
woodcs evaluate --config configs/experiment.yaml   # all checkpoints, test A and test B
woodcs stats    --metrics results/metrics.csv      # Friedman + Nemenyi + CD diagram
woodcs report   --metrics results/metrics.csv      # rewrites the tables in README
woodcs app predict --image sample.jpg --declared "Cedrela odorata"
```

`scripts/run_all.sh` runs the 24 configurations × 3 seeds in order.

## Repository Structure

```
wood-species-cross-source/
├── README.md
├── LICENSE · CITATION.cff · ATTRIBUTION.md
├── pyproject.toml · requirements.txt
├── configs/experiment.yaml          frozen factors, hyperparameters, thresholds
├── data/
│   ├── README.md                    datasheets for both datasets
│   ├── taxonomy/genus_map.csv       genus-level cross (output of woodcs taxonomy)
│   ├── splits/                      manifest.json + manifest.sha256 (generated)
│   └── raw/                         images (not versioned)
├── src/woodcs/
│   ├── download.py · taxonomy.py · splits.py
│   ├── normalize.py · patches.py · datasets.py
│   ├── models.py · train.py · evaluate.py · stats.py · report.py
│   ├── cli.py
│   └── app/screening.py             checkpoint application
├── scripts/run_all.sh
├── results/                         metrics.csv, cd_diagram.png (generated)
├── docs/
│   ├── Ramirez_Benavides_2026_proyecto_tesis.pdf
│   └── figures/
└── tests/
```

## Ethics and Data Governance

- Both datasets are public and used under their own terms (see `ATTRIBUTION.md`). No image is redistributed here.
- No personal data is processed. Images show wood surfaces only.
- The application is a **screening** tool: it flags discrepancies between predicted and declared species and refers low-confidence cases to a wood anatomist. It does not determine legality or geographic origin and does not replace expert testimony.
- Thresholds and partitions are declared before experiments; results are reported for every configuration, including failures of the hypothesis.
- A naturalistic evaluation with inspectors at a SERFOR checkpoint is declared as future work and will require its own authorization.

## License

Code: [MIT](LICENSE). Thesis document and figures in `docs/`: © 2026 Eduardo Anthony Ramirez Benavides, CC BY 4.0. Datasets keep their original licenses.

## Citation

```bibtex
@mastersthesis{ramirez2026woodcs,
  author = {Ramirez Benavides, Eduardo Anthony},
  title  = {Identificación automática de especies maderables a partir de imágenes macroscópicas para la verificación de la especie declarada en los puntos de control forestal del Perú},
  school = {Universidad Nacional Mayor de San Marcos},
  year   = {2026},
  type   = {Proyecto de tesis de maestría},
  url    = {https://github.com/eduardoramirez1396/wood-species-cross-source}
}
```

References cited in this README: Cano Saenz et al. (2022) https://doi.org/10.17632/yzzcbyvgmh.3 · Demšar (2006) *JMLR* 7 · Filho et al. (2014) https://doi.org/10.1007/s00138-014-0592-7 · Gebru et al. (2021) https://doi.org/10.1145/3458723 · Ravindran et al. (2021) https://doi.org/10.3389/fpls.2021.647515
