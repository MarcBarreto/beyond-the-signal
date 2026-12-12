import os
import zlib

import cv2
import numpy as np
import pandas as pd
from PIL import Image

CONDITIONS = ["original", "fg_only", "bg_only", "bg_inpaint", "mixed_same", "mixed_rand"]
SIZE = (224, 224)
IMAGE_SUFFIXES = (".jpeg", ".jpg", ".png")


def index_dataset(images_dir, masks_dir):
    masks = {}
    for directory, _, files in os.walk(masks_dir):
        for name in files:
            if name.lower().endswith(IMAGE_SUFFIXES):
                masks.setdefault(name, os.path.join(directory, name))
    items = []
    for directory, _, files in os.walk(images_dir):
        for name in sorted(files):
            if name.lower().endswith(IMAGE_SUFFIXES) and name in masks:
                items.append((name, os.path.join(directory, name), os.path.basename(directory), masks[name]))
    table = pd.DataFrame(items, columns=["name", "path", "cls", "mask_path"]).drop_duplicates("name")
    if table.empty:
        raise FileNotFoundError("No image with a matching object mask was found.")
    return table.reset_index(drop=True)


def load_pair(path, mask_path):
    image = np.array(Image.open(path).convert("RGB").resize(SIZE)).astype(np.float32)
    mask = np.asarray(Image.open(mask_path).convert("1").resize(SIZE), bool)
    return image, mask


def inpaint(image, mask, dilate=7, radius=5):
    hole = cv2.dilate(mask.astype(np.uint8), np.ones((dilate, dilate), np.uint8))
    return cv2.inpaint(image.astype(np.uint8), hole, radius, cv2.INPAINT_TELEA).astype(np.float32)


def build_conditions(image, mask, fill, background_same, background_rand):
    mask = mask[..., None]
    return {"original": image,
            "fg_only": np.where(mask, image, fill),
            "bg_only": np.where(mask, fill, image),
            "bg_inpaint": inpaint(image, mask[..., 0]),
            "mixed_same": np.where(mask, image, background_same),
            "mixed_rand": np.where(mask, image, background_rand)}


def pick_donors(table, index, rng):
    current = table.iloc[index]
    same = table[(table.cls == current.cls) & (table.name != current.name)]
    other = table[table.cls != current.cls]
    if same.empty or other.empty:
        return None, None
    return same.iloc[rng.integers(len(same))], other.iloc[rng.integers(len(other))]


def save_examples(conditions, name, out_dir, n_saved, limit=8):
    if n_saved >= limit:
        return n_saved
    directory = os.path.join(out_dir, "context_examples")
    os.makedirs(directory, exist_ok=True)
    strip = np.concatenate([np.clip(conditions[c], 0, 255).astype(np.uint8) for c in CONDITIONS], 1)
    Image.fromarray(strip).save(os.path.join(directory, os.path.splitext(name)[0] + ".png"))
    return n_saved + 1


def iterate_items(table, output, classes=None, n_max=None, seed=0, min_object=0.01, max_object=0.95):
    done = set(pd.read_csv(output).image) if os.path.exists(output) else set()
    targets = list(range(len(table)))
    if classes:
        targets = [i for i in targets if table.cls.iloc[i] in classes]
    if n_max:
        targets = sorted(np.random.default_rng(seed).permutation(targets)[:n_max].tolist())
    pending = [i for i in targets if table.name.iloc[i] not in done]
    print(f"targets: {len(targets)} | done: {len(targets) - len(pending)} | output: {output}")
    for i in pending:
        current = table.iloc[i]
        image, mask = load_pair(current.path, current.mask_path)
        if not (min_object <= mask.mean() <= max_object):
            continue
        rng = np.random.default_rng(seed + zlib.crc32(current["name"].encode()) % 10 ** 6)
        found = False
        for _ in range(20):
            same, other = pick_donors(table, i, rng)
            if same is None:
                break
            image_same, mask_same = load_pair(same.path, same.mask_path)
            image_rand, mask_rand = load_pair(other.path, other.mask_path)
            if min_object <= mask_same.mean() <= max_object and min_object <= mask_rand.mean() <= max_object:
                found = True
                break
        if not found:
            continue
        yield current, image, mask, inpaint(image_same, mask_same), inpaint(image_rand, mask_rand), {
            "donor_same": same["name"], "donor_rand": other["name"], "donor_rand_cls": other["cls"],
            "gt_area": float(mask.mean()), "donor_same_area": float(mask_same.mean()),
            "donor_rand_area": float(mask_rand.mean())}
