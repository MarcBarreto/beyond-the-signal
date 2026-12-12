import numpy as np

from .utils import normalize_0_1


def stack_masks(image, masks):
    masks = np.array(masks)
    masks = np.repeat(np.expand_dims(masks, axis=1), 3, axis=1)
    if masks.shape[2:] != image.shape[1:]:
        masks = np.resize(masks, (masks.shape[0], masks.shape[1], image.shape[1], image.shape[2]))
    return masks


def compose_float(image, masks, noise):
    masks = stack_masks(image, masks)
    return np.array(image[None] * masks + (1 - masks) * noise[None], np.float32)


def compose_uint8(image, masks, noise):
    masks = stack_masks(image, masks)
    return np.array(image[None] * masks + (1 - masks) * noise[None], np.uint8)


def min_max_batch(images):
    return np.array([normalize_0_1(image) for image in images], dtype=np.float32)
