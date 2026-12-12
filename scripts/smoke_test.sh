#!/usr/bin/env bash
set -euo pipefail

OUT=${OUT:-results/smoke}
python scripts/make_fake_rival10.py --out "$OUT/fake-rival10"
python -m beyond_signal.experiments.ipha_rival10 --config configs/smoke_yolo11.yaml --model YOLO11n \
  --data-root "$OUT/fake-rival10" --out "$OUT/ipha/YOLO11n"
python -m beyond_signal.experiments.ipha_rival10 --config configs/smoke_yolo11.yaml --model YOLO11n \
  --data-root "$OUT/fake-rival10" --search least --out "$OUT/ipha_least/YOLO11n"
python -m beyond_signal.analysis.ipha --run "YOLO11n=$OUT/ipha/YOLO11n" --least "YOLO11n=$OUT/ipha_least/YOLO11n" \
  --out "$OUT/analysis/ipha"
python -m beyond_signal.experiments.baselines --config configs/smoke_yolo11.yaml --model YOLO11n \
  --ipha-csv "$OUT/analysis/ipha/per_image.csv" --data-root "$OUT/fake-rival10" --out "$OUT/baselines"
python -m beyond_signal.analysis.baselines --ipha-csv "$OUT/analysis/ipha/per_image.csv" --model YOLO11n \
  --baselines "$OUT/baselines/baselines_YOLO11n_norm_mean.csv" --out "$OUT/analysis/baselines"
python -m beyond_signal.experiments.context --config configs/smoke_yolo11.yaml --model YOLO11n \
  --data-root "$OUT/fake-rival10" --out "$OUT/context"
python -m beyond_signal.analysis.context --run "YOLO11n=$OUT/context/context_YOLO11n_norm_mean.csv" \
  --control "YOLO11n=$OUT/analysis/ipha/per_image.csv" --out "$OUT/analysis/context"
echo "Smoke test finished: $OUT"
