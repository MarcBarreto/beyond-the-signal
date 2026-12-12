# Beyond the Signal

Code to reproduce the experiments of **"Beyond the Signal: Background Bias and Fragility of Optimization-Based Interpretability in Vision Models"** (IEEE Latin America Transactions).

The repository contains:

- **IPHA-GA**, the region-based genetic-algorithm version of IPHA, used to find the most and the least important rectangular region of an image for a classifier (YOLO11-cls) or an image–text model (CLIP).
- The **background-bias analysis** on RIVAL-10: overlap between the explanation and the object (IoU and Object Precision), gradient-based baselines with the same pixel budget, and the foreground/background context experiment (Mixed-Same / Mixed-Rand).
- The **sensitivity analysis** on CIFAR-10: GA-Attacker, a sparse adversarial perturbation that targets the relevance map of IPHA-GA, with seed-variability and random-perturbation controls.
- Analysis scripts that compute the statistics (bootstrap confidence intervals, Friedman, Wilcoxon with Holm correction, exact McNemar) and write the LaTeX tables of the paper.

## Repository structure

```
beyond-the-signal/
├── beyond_signal/
│   ├── ga/
│   │   ├── base.py             genetic-algorithm loop with early stopping
│   │   ├── regions.py          rectangle encoding, crossover/mutation helpers
│   │   ├── interpreter.py      IPHA-GA: most important region + relevance map
│   │   ├── least_important.py  rectangle search for the least important region
│   │   └── attacker.py         GA-Attacker (sparse perturbation against the relevance map)
│   ├── models/
│   │   ├── yolo.py             YOLO11-cls wrapper and fitness
│   │   ├── clip.py             CLIP (Hugging Face and OpenCLIP) wrapper and fitness
│   │   └── resnet.py           CIFAR-10 ResNet-34 and fitness
│   ├── data/                   RIVAL-10 and CIFAR-10 loaders
│   ├── experiments/            runnable experiments (python -m beyond_signal.experiments.<name>)
│   ├── analysis/               statistics and LaTeX tables (python -m beyond_signal.analysis.<name>)
│   ├── attribution.py          Captum baselines and Grad-CAM for ViT
│   ├── context.py              foreground/background conditions with inpainting
│   ├── masking.py              composition of masked inputs
│   ├── metrics.py              IoU, Object Precision, Spearman, top-k intersection, Jaccard
│   ├── stats.py                bootstrap CI, Holm, McNemar, paired tests
│   └── utils.py                seeds, substitution images, configuration helpers
├── configs/                    hyperparameters of each experiment
├── scripts/                    data download, full reproduction and smoke test
└── tests/                      unit tests
```

## Installation

Python 3.12 and a CUDA GPU are recommended (the experiments were run on Kaggle GPUs).

```bash
git clone https://github.com/MarcBarreto/beyond-the-signal.git
cd beyond-the-signal
pip install -e ".[download,test]"
```

or `pip install -r requirements.txt`.

## Data and weights

| Resource | Source | Used in |
|---|---|---|
| RIVAL-10 images, object masks and prompts | Kaggle dataset [`markbarreto/custom-rival10`](https://www.kaggle.com/datasets/markbarreto/custom-rival10) | Section IV |
| CIFAR-10 ResNet-34 weights (`resnet_cifar10.pth`) | Kaggle model [`markbarreto/resnet_cifar10`](https://www.kaggle.com/models/markbarreto/resnet_cifar10) | Section V |
| CIFAR-10 test set | downloaded automatically by torchvision | Section V |
| YOLO11-cls weights | downloaded automatically by Ultralytics | Section IV |
| CLIP checkpoints | downloaded automatically from Hugging Face / OpenCLIP | Section IV |

With a Kaggle API token configured:

```bash
python scripts/download_data.py --out data
```

This creates `data/custom-rival10` and `data/resnet_cifar10.pth`. Without the token, download both from the links above. The RIVAL-10 folder must contain:

```
custom-rival10/
├── images/images/<class>/<wnid>_ILSVRC2012_val_<id>.JPEG
├── entire_object_masks/entire_object_masks/<wnid>_ILSVRC2012_val_<id>.JPEG
└── metadata/
    ├── label_mappings.json
    └── descriptors_rival10.json
```

On Kaggle, attach the dataset and the model to the notebook and pass `/kaggle/input/custom-rival10` as `--data-root` and `/kaggle/input/resnet_cifar10/pytorch/default/1/resnet_cifar10.pth` as `--weights`.

## Quick check

```bash
pytest -q
bash scripts/smoke_test.sh
```

The smoke test creates a tiny synthetic RIVAL-10 folder and runs the YOLO11n pipeline (IPHA-GA, least important region, baselines, context and analyses) with a few GA iterations. It takes a few minutes on a CPU and downloads the YOLO11n weights.

## Reproducing the paper

`scripts/reproduce_paper.sh` runs every experiment and analysis in order. Each command below can also be run on its own. All experiments write one file per image (or append to a CSV) and **skip what is already done**, so an interrupted run continues when the same command is executed again.

| Paper | Experiment | Analysis output |
|---|---|---|
| Table III | `experiments.baselines` (YOLO11) | `results/analysis/baselines_yolo/table.tex` |
| Table IV | `experiments.baselines` (CLIP ViT-B/32) | `results/analysis/baselines_clip/table.tex` |
| Table V | `experiments.ipha_rival10` (YOLO11, most and least) | `results/analysis/ipha_yolo/table.tex` |
| Table VI | `experiments.ipha_rival10` (CLIP) | `results/analysis/ipha_clip/table.tex` |
| Substitution sensitivity (IV.C) | `experiments.ipha_rival10 --noise` (ViT-B/32) | `results/analysis/ipha_clip_noise/` |
| Table VII | `experiments.context` | `results/analysis/context/table.tex` |
| Table VIII | `experiments.sensitivity` | `results/analysis/sensitivity/table.tex` |

### 1. IPHA-GA on RIVAL-10 (Tables V and VI)

```bash
DATA=data/custom-rival10

for M in YOLO11n YOLO11m YOLO11x; do
  python -m beyond_signal.experiments.ipha_rival10 --config configs/yolo11.yaml --model $M \
    --data-root $DATA --out results/ipha/yolo/$M
  python -m beyond_signal.experiments.ipha_rival10 --config configs/yolo11.yaml --model $M \
    --data-root $DATA --search least --out results/ipha/yolo_least/$M
done

python -m beyond_signal.analysis.ipha \
  --run YOLO11n=results/ipha/yolo/YOLO11n --least YOLO11n=results/ipha/yolo_least/YOLO11n \
  --run YOLO11m=results/ipha/yolo/YOLO11m --least YOLO11m=results/ipha/yolo_least/YOLO11m \
  --run YOLO11x=results/ipha/yolo/YOLO11x --least YOLO11x=results/ipha/yolo_least/YOLO11x \
  --out results/analysis/ipha_yolo
```

For CLIP, use `--config configs/clip.yaml` and `--model` one of `ViT-B/32`, `ViT-L/14`, `ConvNeXt-B`, `ConvNeXt-L`. Each image is explained with every prompt of its class (three prompts per image):

```bash
python -m beyond_signal.experiments.ipha_rival10 --config configs/clip.yaml --model "ViT-B/32" \
  --data-root $DATA --out results/ipha/clip/ViT-B-32
python -m beyond_signal.analysis.ipha --run "ViT-B/32=results/ipha/clip/ViT-B-32" \
  --run "ViT-L/14=results/ipha/clip/ViT-L-14" --run "ConvNeXt-B=results/ipha/clip/ConvNeXt-B" \
  --run "ConvNeXt-L=results/ipha/clip/ConvNeXt-L" --out results/analysis/ipha_clip
```

Sensitivity to the substitution value: run ViT-B/32 again with `--noise black`, `--noise white` and `--noise gaussian`, and analyse the four runs together, naming each run after its substitution value (`--run norm_mean=... --run black=...`).

Useful options of `experiments.ipha_rival10`:

| Option | Meaning |
|---|---|
| `--search most \| least` | most important region (IPHA-GA) or least important region (minimisation under the same area constraint) |
| `--noise` | substitution value outside the region: `norm_mean` (default), `black`, `white`, `gaussian` |
| `--classes truck car ...` | restrict to some RIVAL-10 classes |
| `--start N --end M` | process only images N to M−1 of the ordered list, to split the work across sessions |
| `--max-hours H` | stop cleanly after H hours (e.g. `11.5` on Kaggle) |
| `--save-relevance-maps` | also store the relevance map of every explanation |
| `--dtype float32` | CLIP precision (default `float16`, as in the paper) |

Each image produces `<image>.joblib` with one record per explanation: model, prompt or predicted class, original and region scores, box, IoU, Object Precision, object coverage, region area, object area and number of GA iterations. `analysis.ipha` writes `per_image.csv`, `summary.csv` (mean and 95% bootstrap CI of every metric), `tests_between_groups.csv` (Friedman and Wilcoxon–Holm across models, with paired differences), `tests_within_group.csv` (most vs. least important region and vs. chance), `table.tex` and `log.txt`.

### 2. Gradient-based baselines (Tables III and IV)

The baselines keep, for each image, exactly the number of pixels of the IPHA-GA region, so they need the `per_image.csv` of step 1.

```bash
for M in YOLO11n YOLO11m YOLO11x; do
  python -m beyond_signal.experiments.baselines --config configs/yolo11.yaml --model $M \
    --ipha-csv results/analysis/ipha_yolo/per_image.csv --data-root $DATA --out results/baselines/yolo
done
python -m beyond_signal.analysis.baselines --ipha-csv results/analysis/ipha_yolo/per_image.csv \
  --model YOLO11n --baselines results/baselines/yolo/baselines_YOLO11n_norm_mean.csv \
  --model YOLO11m --baselines results/baselines/yolo/baselines_YOLO11m_norm_mean.csv \
  --model YOLO11x --baselines results/baselines/yolo/baselines_YOLO11x_norm_mean.csv \
  --out results/analysis/baselines_yolo

python -m beyond_signal.experiments.baselines --config configs/clip.yaml --model "ViT-B/32" \
  --ipha-csv results/analysis/ipha_clip/per_image.csv --data-root $DATA --n-sample 1000 --out results/baselines/clip
python -m beyond_signal.analysis.baselines --ipha-csv results/analysis/ipha_clip/per_image.csv \
  --model "ViT-B/32" --baselines results/baselines/clip/baselines_ViT-B-32_norm_mean.csv \
  --out results/analysis/baselines_clip
```

Methods: Saliency, Guided Backpropagation, Grad-CAM (last layer before the YOLO11 head; last Transformer block of ViT-B/32 reshaped into a 7×7 grid), Gradient SHAP (20 samples), Integrated Gradients (black baseline, 50 steps) and Input×Gradient. For CLIP, 1,000 image–prompt pairs are drawn at random (seed 0) from those explained by IPHA-GA.

### 3. Foreground–background context (Table VII)

```bash
for M in YOLO11n YOLO11m YOLO11x; do
  python -m beyond_signal.experiments.context --config configs/yolo11.yaml --model $M --data-root $DATA --out results/context
done
for M in "ViT-B/32" "ViT-L/14"; do
  python -m beyond_signal.experiments.context --config configs/clip.yaml --model "$M" --data-root $DATA --out results/context
done
python -m beyond_signal.analysis.context \
  --run YOLO11n=results/context/context_YOLO11n_norm_mean.csv --control YOLO11n=results/analysis/ipha_yolo/per_image.csv \
  --run YOLO11m=results/context/context_YOLO11m_norm_mean.csv --control YOLO11m=results/analysis/ipha_yolo/per_image.csv \
  --run YOLO11x=results/context/context_YOLO11x_norm_mean.csv --control YOLO11x=results/analysis/ipha_yolo/per_image.csv \
  --run "ViT-B/32=results/context/context_ViT-B-32_norm_mean.csv" --control "ViT-B/32=results/analysis/ipha_clip/per_image.csv" \
  --run "ViT-L/14=results/context/context_ViT-L-14_norm_mean.csv" --control "ViT-L/14=results/analysis/ipha_clip/per_image.csv" \
  --out results/analysis/context
```

Every image with an object mask is evaluated under six conditions: original, foreground only, background only (fill), background only (inpainted), Mixed-Same and Mixed-Rand (object pasted onto the inpainted background of another image of the same or of a different class, following Xiao et al., ICLR 2021). For YOLO11 the outcome is whether the predicted class is preserved; for CLIP it is the zero-shot accuracy among the ten classes. The `--control` files compare foreground-only inputs with the IPHA-GA regions. The first eight images are saved as examples in `results/context/context_examples/`.

### 4. Sensitivity of IPHA-GA on CIFAR-10 (Table VIII)

```bash
python -m beyond_signal.experiments.sensitivity --config configs/cifar10.yaml \
  --weights data/resnet_cifar10.pth --cifar-root data/cifar10 --out results/sensitivity
python -m beyond_signal.analysis.sensitivity --runs results/sensitivity --correct-only \
  --out results/analysis/sensitivity
```

For each test image (`image_ids` in `configs/cifar10.yaml`, the 107 images of the paper), the experiment

1. runs IPHA-GA with 10 seeds on the original image;
2. runs GA-Attacker with the seed of the first run, maximising 1 − Spearman between the relevance maps, with at most 50 perturbed values, |δ| ≤ 16/255 in the normalised space, support restricted to the 25% most relevant pixels and the predicted class preserved;
3. runs IPHA-GA with the 10 seeds on the attacked image and on three random perturbations with the same constraints.

The analysis reports the five comparisons of Table VIII (different seeds; random perturbation and GA-Attacker across seeds; random perturbation and GA-Attacker with the attacker's seed) for the relevance map, the threshold-free map and the best region. `--correct-only` keeps the images whose prediction matches the label, and relevance-map metrics are computed only on images whose maps are never empty. Use `--image-ids 0-9` to run a subset, or `--config configs/smoke_cifar10.yaml` for a fast check with very few GA iterations. GA-Attacker is expensive (tens of minutes per image on a GPU).

## Hyperparameters

| Parameter | YOLO11 (`configs/yolo11.yaml`) | CLIP (`configs/clip.yaml`) | CIFAR-10 interpreter | GA-Attacker |
|---|---|---|---|---|
| Population | 50 | 50 | 50 | 10 |
| Max. iterations | 1000 | 532 | 1000 | 50 |
| Selection size | 10 | 10 | 10 | 2 |
| Crossover probability | 0.7 | 0.6601 | 0.7 | 0.7 |
| Mutation probability | 0.25 | 0.25 | 0.25 | 0.1 |
| Mutation range (δ, pixels) | 5 | 100 | 5 | – |
| Convergence factor | 0.001 | 0.0026 | 0.001 | 0.001 |
| Early-stopping threshold | 500 | 250 | 500 | 25 |
| Patience | 10 | 10 | 10 | 10 |
| Box shape (area constraint) | 158×158 (33.6–50.4%) | 158×158 (33.6–50.4%) | 16×16 | – |

CLIP models: `openai/clip-vit-base-patch32`, `openai/clip-vit-large-patch14` (Hugging Face) and OpenCLIP `convnext_base` (`laion400m_s13b_b51k`) and `convnext_large_d` (`laion2b_s26b_b102k_augreg`).

## Reproducibility notes

- The random state is fixed per image (`seed = 50 + crc32(image name) mod 100000`), so any subset of images, in any order and in any number of sessions, gives the same result on the same hardware and library versions.
- The Section V pipeline was checked to produce bit-identical regions, relevance maps, perturbations and summary statistics to the original research code.
- GPU kernels, half precision (CLIP) and library versions can change the scores slightly, and the genetic algorithm amplifies small differences, so results for individual images may differ across machines while the aggregated statistics agree.

## Running on Kaggle

```python
!git clone -q https://github.com/MarcBarreto/beyond-the-signal.git
%cd beyond-the-signal
!pip install -q -e .
!python -m beyond_signal.experiments.ipha_rival10 --config configs/yolo11.yaml --model YOLO11n \
    --data-root /kaggle/input/custom-rival10 --out /kaggle/working/ipha/yolo/YOLO11n --max-hours 11.5
```

Sessions are limited to 12 hours. Use `--max-hours` to stop cleanly, save `/kaggle/working` as a dataset, and run the same command in a new session with the previous outputs copied to the output folder; finished images are skipped. To use several sessions in parallel, split the images with `--start` and `--end`.

## Citation

```bibtex
@article{barreto2026beyond,
  title   = {Beyond the Signal: Background Bias and Fragility of Optimization-Based Interpretability in Vision Models},
  author  = {Barreto, Marcelo Henrique L. and Santos, Fl{\'a}vio Arthur O. and Zanchettin, Cl{\'e}ber and Matos, Leonardo N. and Britto, Andr{\'e}},
  journal = {IEEE Latin America Transactions},
  year    = {2026}
}
```

## License

MIT. See [LICENSE](LICENSE).
