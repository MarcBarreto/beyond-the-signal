import argparse
import json
import os

import numpy as np
from PIL import Image

CLASSES = {"truck": ["moving van", "semi"], "car": ["waggon", "convertible"]}
WNIDS = {"truck": ["n03796401", "n04467665"], "car": ["n03100240", "n02814533"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/fake-rival10")
    parser.add_argument("--images-per-class", type=int, default=3)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    images_dir = os.path.join(args.out, "images", "images")
    masks_dir = os.path.join(args.out, "entire_object_masks", "entire_object_masks")
    metadata_dir = os.path.join(args.out, "metadata")
    for directory in (masks_dir, metadata_dir):
        os.makedirs(directory, exist_ok=True)
    label_mappings, descriptors = {}, {}
    for index, (folder, keys) in enumerate(CLASSES.items()):
        os.makedirs(os.path.join(images_dir, folder), exist_ok=True)
        for key in keys:
            label_mappings[key] = [folder, index]
            descriptors[key] = [f"a photo of a {key} {folder}", f"a photo of a {folder}"]
        for i in range(args.images_per_class):
            name = f"{WNIDS[folder][i % 2]}_ILSVRC2012_val_{index:04d}{i:04d}.JPEG"
            image = Image.fromarray(rng.integers(0, 256, (8, 8, 3)).astype(np.uint8)).resize((256, 256))
            image.save(os.path.join(images_dir, folder, name))
            mask = np.zeros((256, 256), np.uint8)
            y, x = rng.integers(20, 120, 2)
            mask[y:y + 110, x:x + 110] = 255
            Image.fromarray(mask).save(os.path.join(masks_dir, name))
    with open(os.path.join(metadata_dir, "label_mappings.json"), "w", encoding="utf-8") as handle:
        json.dump(label_mappings, handle, indent=2)
    with open(os.path.join(metadata_dir, "descriptors_rival10.json"), "w", encoding="utf-8") as handle:
        json.dump(descriptors, handle, indent=2)
    print(f"Fake RIVAL-10 written to {args.out}")


if __name__ == "__main__":
    main()
