#!/usr/bin/env bash
set -euo pipefail

DATA=${DATA:-data/custom-rival10}
WEIGHTS=${WEIGHTS:-data/resnet_cifar10.pth}
CIFAR=${CIFAR:-data/cifar10}
OUT=${OUT:-results}

YOLO_MODELS=(YOLO11n YOLO11m YOLO11x)
CLIP_MODELS=("ViT-B/32" "ViT-L/14" "ConvNeXt-B" "ConvNeXt-L")
safe() { echo "${1//\//-}"; }

for M in "${YOLO_MODELS[@]}"; do
  python -m beyond_signal.experiments.ipha_rival10 --config configs/yolo11.yaml --model "$M" \
    --data-root "$DATA" --out "$OUT/ipha/yolo/$M"
  python -m beyond_signal.experiments.ipha_rival10 --config configs/yolo11.yaml --model "$M" \
    --data-root "$DATA" --search least --out "$OUT/ipha/yolo_least/$M"
done
python -m beyond_signal.analysis.ipha \
  $(for M in "${YOLO_MODELS[@]}"; do echo --run "$M=$OUT/ipha/yolo/$M" --least "$M=$OUT/ipha/yolo_least/$M"; done) \
  --out "$OUT/analysis/ipha_yolo"

for M in "${CLIP_MODELS[@]}"; do
  python -m beyond_signal.experiments.ipha_rival10 --config configs/clip.yaml --model "$M" \
    --data-root "$DATA" --out "$OUT/ipha/clip/$(safe "$M")"
done
python -m beyond_signal.analysis.ipha \
  $(for M in "${CLIP_MODELS[@]}"; do echo --run "$M=$OUT/ipha/clip/$(safe "$M")"; done) \
  --out "$OUT/analysis/ipha_clip"

for N in black white gaussian; do
  python -m beyond_signal.experiments.ipha_rival10 --config configs/clip.yaml --model "ViT-B/32" --noise "$N" \
    --data-root "$DATA" --out "$OUT/ipha/clip_noise/$N"
done
python -m beyond_signal.analysis.ipha --run "norm_mean=$OUT/ipha/clip/ViT-B-32" \
  $(for N in black white gaussian; do echo --run "$N=$OUT/ipha/clip_noise/$N"; done) \
  --out "$OUT/analysis/ipha_clip_noise"

for M in "${YOLO_MODELS[@]}"; do
  python -m beyond_signal.experiments.baselines --config configs/yolo11.yaml --model "$M" \
    --ipha-csv "$OUT/analysis/ipha_yolo/per_image.csv" --data-root "$DATA" --out "$OUT/baselines/yolo"
done
python -m beyond_signal.analysis.baselines --ipha-csv "$OUT/analysis/ipha_yolo/per_image.csv" \
  $(for M in "${YOLO_MODELS[@]}"; do echo --model "$M" --baselines "$OUT/baselines/yolo/baselines_${M}_norm_mean.csv"; done) \
  --out "$OUT/analysis/baselines_yolo"

python -m beyond_signal.experiments.baselines --config configs/clip.yaml --model "ViT-B/32" \
  --ipha-csv "$OUT/analysis/ipha_clip/per_image.csv" --data-root "$DATA" --n-sample 1000 --out "$OUT/baselines/clip"
python -m beyond_signal.analysis.baselines --ipha-csv "$OUT/analysis/ipha_clip/per_image.csv" \
  --model "ViT-B/32" --baselines "$OUT/baselines/clip/baselines_ViT-B-32_norm_mean.csv" \
  --out "$OUT/analysis/baselines_clip"

for M in "${YOLO_MODELS[@]}"; do
  python -m beyond_signal.experiments.context --config configs/yolo11.yaml --model "$M" --data-root "$DATA" \
    --out "$OUT/context"
done
for M in "ViT-B/32" "ViT-L/14"; do
  python -m beyond_signal.experiments.context --config configs/clip.yaml --model "$M" --data-root "$DATA" \
    --out "$OUT/context"
done
python -m beyond_signal.analysis.context \
  $(for M in "${YOLO_MODELS[@]}"; do echo --run "$M=$OUT/context/context_${M}_norm_mean.csv" --control "$M=$OUT/analysis/ipha_yolo/per_image.csv"; done) \
  $(for M in "ViT-B/32" "ViT-L/14"; do echo --run "$M=$OUT/context/context_$(safe "$M")_norm_mean.csv" --control "$M=$OUT/analysis/ipha_clip/per_image.csv"; done) \
  --out "$OUT/analysis/context"

python -m beyond_signal.experiments.sensitivity --config configs/cifar10.yaml --weights "$WEIGHTS" \
  --cifar-root "$CIFAR" --out "$OUT/sensitivity"
python -m beyond_signal.analysis.sensitivity --runs "$OUT/sensitivity" --correct-only --out "$OUT/analysis/sensitivity"
