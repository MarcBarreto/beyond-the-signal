import argparse
import os

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from ..context import CONDITIONS, build_conditions, index_dataset, iterate_items, save_examples
from ..data.rival10 import load_metadata, resolve_paths
from ..utils import append_rows, get_device, load_config, safe_name, set_global_seed, substitution_image


def run_yolo(args, config, table, output):
    from ..models.yolo import YoloClassifier

    device = get_device(args.device)
    classifier = YoloClassifier(config["models"][args.model]["weights"], device=device)
    rows, processed, n_saved = [], 0, 0

    def probabilities(images):
        batch = np.stack([image.transpose(2, 0, 1) for image in images]).astype(np.float32)
        batch = np.stack([(b - b.min()) / max(b.max() - b.min(), 1e-8) for b in batch])
        with torch.no_grad():
            return classifier.probabilities(torch.from_numpy(batch)).cpu().numpy()

    for current, image, mask, background_same, background_rand, info in tqdm(
            iterate_items(table, output, args.classes, args.n_max, args.seed)):
        _, target = classifier.predicted_class(Image.fromarray(image.astype(np.uint8)))
        fill = substitution_image(args.noise, image.shape[0], image.shape[1]).transpose(1, 2, 0)
        conditions = build_conditions(image, mask, fill, background_same, background_rand)
        n_saved = save_examples(conditions, current["name"], args.out, n_saved)
        for condition, p in zip(CONDITIONS, probabilities([conditions[c] for c in CONDITIONS])):
            rows.append({"image": current["name"], "cls": current["cls"], "condition": condition,
                         "target": int(target), "score": float(p[target]), "top1": int(p.argmax()),
                         "preserved": bool(p.argmax() == target), "noise": args.noise, **info})
        processed += 1
        if processed % args.flush_every == 0:
            append_rows(rows, output)
    append_rows(rows, output)


def run_clip(args, config, table, label_mappings, descriptors, output):
    from ..models.clip import ClipModel

    spec = config["models"][args.model]
    clip_model = ClipModel(spec["name"], backend="huggingface", dtype="float32", device=get_device(args.device))
    folder_prompts = {}
    for key, values in descriptors.items():
        folder_prompts.setdefault(label_mappings[key][0], []).extend(values)
    missing = sorted(set(table.cls) - set(folder_prompts))
    if missing:
        raise ValueError(f"Classes without prompts: {missing}")
    class_names = sorted(folder_prompts)
    prompts = [p for c in class_names for p in folder_prompts[c]]
    owner = np.array([c for c in class_names for _ in folder_prompts[c]])
    tokens = clip_model.processor(text=prompts, return_tensors="pt", padding=True).to(clip_model.device)
    output_prompts = output.replace(".csv", "_per_prompt.csv")
    rows, prompt_rows, processed, n_saved = [], [], 0, 0

    for current, image, mask, background_same, background_rand, info in tqdm(
            iterate_items(table, output, args.classes, args.n_max, args.seed)):
        fill = np.clip(substitution_image(args.noise, image.shape[0], image.shape[1]).transpose(1, 2, 0), 0, 255)
        conditions = build_conditions(image, mask, fill, background_same, background_rand)
        n_saved = save_examples(conditions, current["name"], args.out, n_saved)
        pictures = [np.clip(conditions[c], 0, 255).astype(np.uint8) for c in CONDITIONS]
        pixels = clip_model.processor(images=pictures, return_tensors="pt").pixel_values.to(clip_model.device)
        with torch.no_grad():
            scores = clip_model.model(pixel_values=pixels.to(clip_model.model.dtype), input_ids=tokens.input_ids,
                                      attention_mask=tokens.attention_mask).logits_per_image.float().cpu().numpy()
        for condition, values in zip(CONDITIONS, scores):
            per_class = np.array([values[owner == name].mean() for name in class_names])
            prediction = class_names[int(per_class.argmax())]
            own = owner == current["cls"]
            rows.append({"image": current["name"], "cls": current["cls"], "condition": condition,
                         "score": float(values[own].mean()), "zs_pred": prediction,
                         "preserved": bool(prediction == current["cls"]), "noise": args.noise, **info})
            for prompt, value in zip(np.array(prompts)[own], values[own]):
                prompt_rows.append({"image_id": f"{current['name']} | {prompt}", "condition": condition,
                                    "score": float(value)})
        processed += 1
        if processed % args.flush_every == 0:
            append_rows(rows, output)
            append_rows(prompt_rows, output_prompts)
    append_rows(rows, output)
    append_rows(prompt_rows, output_prompts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--noise", default="norm_mean")
    parser.add_argument("--classes", nargs="+", default=None)
    parser.add_argument("--n-max", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--flush-every", type=int, default=50)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    set_global_seed(50)
    config = load_config(args.config)
    images_dir, masks_dir, metadata_dir = resolve_paths(args.data_root)
    table = index_dataset(images_dir, masks_dir)
    print(f"{len(table)} images with masks in {table.cls.nunique()} classes")
    os.makedirs(args.out, exist_ok=True)
    output = os.path.join(args.out, f"context_{safe_name(args.model)}_{args.noise}.csv")
    if config["family"] == "yolo":
        run_yolo(args, config, table, output)
    else:
        label_mappings, descriptors = load_metadata(metadata_dir)
        run_clip(args, config, table, label_mappings, descriptors, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
