# Data

Images are not versioned. `woodcs download --out data/raw` fetches both datasets and writes `data/raw/LICENSES.txt` with the terms shown by each host at download time.

## Datasheet — FSD-M (source A)

| Field | Value |
|---|---|
| Motivation | Benchmark for forest species recognition from macroscopic images (Filho et al., 2014) |
| Composition | 2 942 images, 41 species of Brazilian flora, transverse surface |
| Collection | Digital camera at ~1 cm from the sample under laboratory conditions; surfaces prepared with a cutting tool |
| Specimen identifier | Encoded in the file name; used as the grouping unit for partitions |
| Preprocessing by authors | None beyond cropping |
| Uses in this project | Training, validation and test A |
| Distribution | Host page of the VRI laboratory, UFPR |
| Maintenance | Static since 2014 |

## Datasheet — Tropical Forest Species (source B)

| Field | Value |
|---|---|
| Motivation | Support identification systems for the control of timber trade in Colombia (Cano Saenz et al., 2022) |
| Composition | 10 792 images, 11 species from the Colombian Pacific and Amazon |
| Collection | Digital loupe in timber warehouses following the Ministry of Environment capture protocol |
| Specimen identifier | Lot / piece encoded in folder and file names; used as the grouping unit |
| Preprocessing by authors | None reported |
| Uses in this project | **Test B only**. Never used for training, model selection or threshold setting |
| Distribution | Mendeley Data, version 3, DOI 10.17632/yzzcbyvgmh.3 |
| Maintenance | Versioned on Mendeley Data |

## Taxonomic cross

`woodcs taxonomy` writes `taxonomy/genus_map.csv` with columns `source, original_label, genus, keep`. Only genera present in both sources are kept; the resulting class list is reported in `results/classes.json`.

## Partition manifest

`woodcs splits` writes `splits/manifest.json` (specimen → partition, source A only) and `splits/manifest.sha256`. The hash is committed before source B is downloaded. `woodcs audit` asserts zero specimen overlap across partitions and zero source-B specimens in any training artifact.
