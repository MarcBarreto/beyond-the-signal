import argparse
import os
import random

import pandas as pd
from tqdm import tqdm

from ..attribution import METHODS, clip_functions, evaluate_methods, yolo_functions
from ..data.rival10 import (class_folders, image_id, list_images, load_image, load_mask, load_metadata,
                            prompts_by_folder, resolve_paths)
from ..utils import append_rows, get_device, load_config, safe_name, set_global_seed, substitution_image


def load_region_areas(csv_path, model_name, noise=None):
    table = pd.read_csv(csv_path)
    table = table[table.model == model_name]
    if noise is not None and "noise" in table:
        table = table[table.noise == noise]
    return dict(zip(table.image_id, table.area_best))


def done_ids(path):
    return set(pd.read_csv(path).image_id) if os.path.exists(path) else set()


def run_yolo(args, config, images_dir, masks_dir, folders, areas, output):
    from ..models.yolo import YoloClassifier

    device = get_device(args.device)
    classifier = YoloClassifier(config["models"][args.model]["weights"], device=device)
    net = classifier.net.eval().to(device)
    layer = net.model[-2]
    done = done_ids(output)
    rows, processed = [], 0
    for folder in folders:
        for path in tqdm(list_images(images_dir, folder), desc=folder):
            key = image_id(path)
            if key not in areas or key in done:
                continue
            image = load_image(path)
            _, class_idx = classifier.predicted_class(image)
            noise = substitution_image(args.noise, image.size[1], image.size[0])
            forward, attribution_input, score_masked = yolo_functions(net, class_idx, image, noise, device)
            rows += evaluate_methods(key, load_mask(masks_dir, path), areas[key], forward, attribution_input,
                                     score_masked, args.methods, gradcam_layer=layer, vit=False, net=net,
                                     noise_type=args.noise)
            processed += 1
            if processed % args.flush_every == 0:
                append_rows(rows, output)
    append_rows(rows, output)


def run_clip(args, config, images_dir, masks_dir, folders, prompts, areas, output):
    from ..models.clip import ClipModel

    spec = config["models"][args.model]
    if spec["backend"] != "huggingface":
        raise ValueError("Gradient baselines are implemented for the Hugging Face CLIP checkpoints only.")
    clip_model = ClipModel(spec["name"], backend="huggingface", dtype="float32", device=get_device(args.device))
    layer = clip_model.model.vision_model.encoder.layers[-1].layer_norm1
    ids = sorted(areas)
    random.Random(args.sample_seed).shuffle(ids)
    selected = set(ids[:args.n_sample]) if args.n_sample else set(ids)
    done = done_ids(output)
    pending_images = {key.split(" | ")[0] for key in selected - done}
    rows, processed = [], 0
    for folder in folders:
        for path in tqdm(list_images(images_dir, folder), desc=folder):
            if os.path.basename(path) not in pending_images:
                continue
            image = load_image(path)
            fill = substitution_image(args.noise, image.size[1], image.size[0]).transpose(1, 2, 0)
            ground_truth = load_mask(masks_dir, path)
            for prompt in prompts[folder]:
                key = image_id(path, prompt)
                if key not in selected or key in done:
                    continue
                forward, attribution_input, score_masked = clip_functions(clip_model, prompt, image, fill)
                rows += evaluate_methods(key, ground_truth, areas[key], forward, attribution_input, score_masked,
                                         args.methods, gradcam_layer=layer, vit=True, net=clip_model.model,
                                         noise_type=args.noise)
                processed += 1
                if processed % args.flush_every == 0:
                    append_rows(rows, output)
    append_rows(rows, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--ipha-csv", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--noise", default="norm_mean")
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--classes", nargs="+", default=None)
    parser.add_argument("--n-sample", type=int, default=1000)
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--flush-every", type=int, default=20)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    set_global_seed(50)
    config = load_config(args.config)
    images_dir, masks_dir, metadata_dir = resolve_paths(args.data_root)
    label_mappings, descriptors = load_metadata(metadata_dir)
    folders = [f for f in class_folders(label_mappings) if not args.classes or f in args.classes]
    areas = load_region_areas(args.ipha_csv, args.model, args.noise)
    if not areas:
        raise ValueError(f"No IPHA-GA regions for model {args.model} and noise {args.noise} in {args.ipha_csv}")
    os.makedirs(args.out, exist_ok=True)
    output = os.path.join(args.out, f"baselines_{safe_name(args.model)}_{args.noise}.csv")
    if config["family"] == "yolo":
        run_yolo(args, config, images_dir, masks_dir, folders, areas, output)
    else:
        run_clip(args, config, images_dir, masks_dir, folders, prompts_by_folder(descriptors, label_mappings),
                 areas, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
