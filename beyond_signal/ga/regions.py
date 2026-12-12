import numpy as np


def set_point(point1, point2, shape, size):
    y1, x1 = point1
    y2, x2 = point2

    if x2 - x1 != shape[1]:
        x2 = x1 + shape[1]
        x2 = min(x2, size[1] - 1)

    if y2 - y1 != shape[0]:
        y2 = y1 + shape[0]
        y2 = min(y2, size[0] - 1)

    y1 = max(0, y1)
    x1 = max(0, x1)
    y2 = min(y2, size[0] - 1)
    x2 = min(x2, size[1] - 1)

    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1

    return y1, x1, y2, x2


def create_point_mask(coords, shape, size=(224, 224)):
    x1 = int(np.clip((coords[1] - shape[1] / 2), 0, size[1] - 1))
    y1 = int(np.clip((coords[0] - shape[0] / 2), 0, size[0] - 1))
    x2 = int(np.clip((coords[1] + shape[1] / 2), 0, size[1] - 1))
    y2 = int(np.clip((coords[0] + shape[0] / 2), 0, size[0] - 1))

    mask = np.zeros((size[0], size[1]), dtype=int)
    y1, x1, y2, x2 = set_point((y1, x1), (y2, x2), shape, size)
    mask[y1:y2 + 1, x1:x2 + 1] = 1
    return mask


def get_box_coordinates(mask):
    rows, cols = np.where(mask == 1)
    x1, x2 = np.min(cols), np.max(cols)
    y1, y2 = np.min(rows), np.max(rows)
    return y1, x1, y2, x2


def create_box_mask(coords, size=(224, 224)):
    y1, x1, y2, x2 = coords
    mask = np.zeros((size[0], size[1]), dtype=int)
    y1, x1, y2, x2 = set_point((y1, x1), (y2, x2), (y2 - y1 + 1, x2 - x1 + 1), size)
    mask[y1:y2 + 1, x1:x2 + 1] = 1
    return mask


def mutate_point_coordinate(coord, delta, min_val, max_val):
    coord += np.random.randint(-delta, delta + 1)
    return np.clip(coord, min_val, max_val - 1)


def box_of(mask):
    mask = np.asarray(mask).astype(bool)
    if not mask.any():
        return None
    rows, cols = np.where(mask)
    return int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max())


def mask_of(box, size):
    mask = np.zeros(size, dtype=bool)
    if box is not None:
        y1, x1, y2, x2 = box
        mask[y1:y2 + 1, x1:x2 + 1] = True
    return mask


def area_bounds(shape, size):
    target = (shape[0] + 1) * (shape[1] + 1)
    return (2 * target // 3) / (size[0] * size[1]), target / (size[0] * size[1])
