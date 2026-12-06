#!/usr/bin/env bash
set -euo pipefail
CFG=configs/experiment.yaml
woodcs splits --config $CFG --seed 11
woodcs audit  --config $CFG
for arch in resnet50 efficientnetv2s densenet201 vit_b16 swin_t deit_b; do
  for norm in on off; do
    for seed in 11 22 33; do
      woodcs train --config $CFG --arch $arch --norm $norm --seed $seed
    done
  done
done
woodcs evaluate --config $CFG
woodcs stats    --metrics results/metrics.csv
woodcs report   --metrics results/metrics.csv
