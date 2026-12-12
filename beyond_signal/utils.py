import os
import zlib

import numpy as np
import torch
import yaml

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2471, 0.2435, 0.2616)


def get_device(device=None):
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_global_seed(seed=50):
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)


def image_seed(name, base_seed=50):
    return base_seed + zlib.crc32(name.encode()) % 100000


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_0_1(image):
    image = image.copy()
    return (image - image.min()) / (image.max() - image.min())


def substitution_image(noise_type, height, width, mean=CLIP_MEAN, std=CLIP_STD):
    if noise_type == "black":
        return np.zeros((3, height, width), dtype=np.float32)
    if noise_type == "white":
        return np.ones((3, height, width), dtype=np.float32) * 255
    if noise_type == "gaussian":
        noise = np.zeros((3, height, width), dtype=np.float32)
        for channel in range(3):
            noise[channel] = np.random.normal(loc=mean[channel], scale=std[channel], size=(height, width))
        return noise
    if noise_type == "norm_mean":
        return np.ones((3, height, width), dtype=np.float32) * np.array(mean)[:, None, None]
    raise ValueError(f"Unknown noise type: {noise_type}")


def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def ga_params(section):
    params = dict(section)
    if params.get("shape") is not None:
        params["shape"] = tuple(params["shape"])
    return params


def parse_id_ranges(text):
    ids = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            ids.extend(range(int(start), int(end) + 1))
        else:
            ids.append(int(part))
    return ids


def append_rows(rows, path):
    import pandas as pd

    if rows:
        pd.DataFrame(rows).to_csv(path, mode="a", index=False, header=not os.path.exists(path))
        rows.clear()


def safe_name(text):
    return text.replace("/", "-").replace(" ", "_")
