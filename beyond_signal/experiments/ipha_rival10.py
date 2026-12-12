import argparse
import json
import os
import time

import joblib
import numpy as np
from tqdm import tqdm

from ..data.rival10 import (class_folders, image_id, iterate_images, load_image, load_mask, load_metadata,
                            prompts_by_folder, resolve_paths)
from ..ga.interpreter import RegionInterpreter
from ..ga.least_important import RegionSearch
from ..ga.regions import area_bounds, box_of
from ..metrics import region_metrics
from ..utils import get_device, ga_params, image_seed, load_config, seed_everything, set_global_seed, \
    substitution_image


def build_model(config, model_key, device, dtype=None):
    spec = config["models"][model_key]
    if config["family"] == "yolo":
        from ..models.yolo import YoloClassifier

        return YoloClassifier(spec["weights"], device=device)
    from ..models.clip import ClipModel

    return ClipModel(spec["name"], backend=spec["backend"], pretrained=spec.get("pretrained"),
                     dtype=dtype or spec.get("dtype", "float16"), device=device)


def explain_region(scorer, params, search):
    if search == "least":
        searcher = RegionSearch(scorer, mode="min", **params)
        score, mask, iterations = searcher.search()
        return score, mask, iterations, None
    interpreter = RegionInterpreter(scorer, **params)
    best_fitness, best_mask, _, _ = interpreter.explain()
    return (float(best_fitness), np.asarray(best_mask, bool), interpreter.history["last_iteration"],
            interpreter.relevance_map)


def record(base, scorer_score, score, mask, iterations, relevance_map, ground_truth, bounds, save_maps):
    row = dict(base)
    row.update({"score_original": float(scorer_score), "score_region": float(score), "box": box_of(mask),
                "iterations": int(iterations), "gt_area": float(ground_truth.mean())})
    row.update(region_metrics(mask, ground_truth, "region"))
    row["in_constraint"] = bool(bounds[0] <= row["area_region"] <= bounds[1])
    if save_maps and relevance_map is not None:
        row["relevance_map"] = np.asarray(relevance_map, np.int32)
    return row


def process_yolo(model, model_key, image, path, folder, ground_truth, args, params, seed, bounds):
    from ..models.yolo import YoloScorer

    confidence, target = model.predicted_class(image)
    noise = substitution_image(args.noise, image.size[1], image.size[0])
    scorer = YoloScorer(model, image, target, noise)
    score, mask, iterations, relevance_map = explain_region(scorer, params, args.search)
    base = {"model": model_key, "image_id": image_id(path), "image_path": path, "class_folder": folder,
            "target": int(target), "target_confidence": float(confidence), "noise": args.noise,
            "search": args.search, "seed": seed}
    return [record(base, scorer.score_image(), score, mask, iterations, relevance_map, ground_truth, bounds,
                   args.save_relevance_maps)]


def process_clip(model, model_key, image, path, folder, ground_truth, args, params, seed, bounds, prompts):
    from ..models.clip import ClipScorer

    rows = []
    for prompt in prompts[folder]:
        noise = substitution_image(args.noise, image.size[1], image.size[0])
        scorer = ClipScorer(model, image, prompt, noise)
        score, mask, iterations, relevance_map = explain_region(scorer, params, args.search)
        base = {"model": model_key, "image_id": image_id(path, prompt), "image_path": path,
                "class_folder": folder, "target": prompt, "noise": args.noise, "search": args.search,
                "seed": seed}
        rows.append(record(base, scorer.score_image(), score, mask, iterations, relevance_map, ground_truth,
                           bounds, args.save_relevance_maps))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--search", choices=["most", "least"], default="most")
    parser.add_argument("--noise", default=None, choices=["norm_mean", "black", "white", "gaussian"])
    parser.add_argument("--classes", nargs="+", default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--base-seed", type=int, default=50)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None, choices=["float16", "float32", "bfloat16"])
    parser.add_argument("--save-relevance-maps", action="store_true")
    parser.add_argument("--max-hours", type=float, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    args.noise = args.noise or config.get("noise", "norm_mean")
    params = ga_params(config["ga"])
    images_dir, masks_dir, metadata_dir = resolve_paths(args.data_root)
    label_mappings, descriptors = load_metadata(metadata_dir)
    folders = [f for f in class_folders(label_mappings) if not args.classes or f in args.classes]
    prompts = prompts_by_folder(descriptors, label_mappings)
    size = tuple(config.get("image_size", (224, 224)))
    bounds = area_bounds(params["shape"], size)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "run_config.json"), "w", encoding="utf-8") as handle:
        json.dump({**vars(args), "ga": {k: v for k, v in params.items()}, "family": config["family"]}, handle,
                  indent=2, default=str)

    set_global_seed(args.base_seed)
    device = get_device(args.device)
    model = build_model(config, args.model, device, args.dtype)
    error_log = os.path.join(args.out, "errors.log")
    started = time.time()

    for folder, path in tqdm(list(iterate_images(images_dir, folders, args.start, args.end)), unit="image"):
        if args.max_hours is not None and time.time() - started > args.max_hours * 3600:
            print("Time budget reached; run the same command again to resume.")
            break
        name = os.path.basename(path)
        output = os.path.join(args.out, os.path.splitext(name)[0] + ".joblib")
        if os.path.exists(output):
            continue
        try:
            ground_truth = load_mask(masks_dir, path, size)
            image = load_image(path, size)
            seed = image_seed(name, args.base_seed)
            seed_everything(seed)
            if config["family"] == "yolo":
                rows = process_yolo(model, args.model, image, path, folder, ground_truth, args, params, seed, bounds)
            else:
                rows = process_clip(model, args.model, image, path, folder, ground_truth, args, params, seed,
                                    bounds, prompts)
            joblib.dump(rows, output, compress=3)
        except Exception as error:
            with open(error_log, "a", encoding="utf-8") as handle:
                handle.write(f"{path}\t{type(error).__name__}: {error}\n")


if __name__ == "__main__":
    main()
