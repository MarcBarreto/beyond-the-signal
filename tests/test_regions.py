import numpy as np

from beyond_signal.ga.regions import area_bounds, box_of, create_box_mask, create_point_mask, get_box_coordinates


def test_box_mask_keeps_original_one_pixel_growth():
    mask = create_box_mask((10, 20, 60, 90), size=(224, 224))
    assert tuple(int(v) for v in get_box_coordinates(mask)) == box_of(mask) == (10, 20, 61, 91)
    assert mask.sum() == 52 * 72


def test_point_mask_stays_inside_image():
    mask = create_point_mask((220, 220), (158, 158), (224, 224))
    y1, x1, y2, x2 = get_box_coordinates(mask)
    assert 0 <= y1 <= y2 < 224 and 0 <= x1 <= x2 < 224


def test_area_bounds_match_paper():
    low, high = area_bounds((158, 158), (224, 224))
    assert np.isclose(high, 25281 / 50176)
    assert np.isclose(low, 16854 / 50176)
