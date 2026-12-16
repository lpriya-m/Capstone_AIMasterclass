"""CPU tests for the metrics. Run with: python test_metrics.py"""
import numpy as np
from PIL import Image

from metrics import depth_correlation, edge_iou


def gradient(h=64, w=64):
    x = np.linspace(0, 255, w)
    return np.tile(x, (h, 1))


def test_depth_identical_is_one():
    d = gradient()
    assert abs(depth_correlation(d, Image.fromarray(d.astype(np.uint8))) - 1.0) < 1e-3


def test_depth_scale_and_offset_invariant():
    d = gradient()
    scaled = Image.fromarray((d * 0.5 + 30).astype(np.uint8))
    assert depth_correlation(d, scaled) > 0.99


def test_depth_unrelated_is_low():
    rng = np.random.default_rng(0)
    d = gradient()
    noise = Image.fromarray(rng.integers(0, 255, d.shape).astype(np.uint8))
    assert abs(depth_correlation(d, noise)) < 0.2


def test_depth_flat_map_returns_zero():
    flat = np.full((32, 32), 100.0)
    assert depth_correlation(flat, Image.fromarray(gradient(32, 32).astype(np.uint8))) == 0.0


def room_with_box(x0):
    img = np.full((128, 128, 3), 200, np.uint8)
    img[40:90, x0:x0 + 30] = 30  # a dark rectangle, like a window or door
    return Image.fromarray(img)


def test_edge_iou_same_image_is_one():
    im = room_with_box(40)
    assert edge_iou(im, im) > 0.99


def test_edge_iou_small_shift_still_matches():
    # A 2 px shift is inside the 3 px tolerance, so it should still match well.
    assert edge_iou(room_with_box(40), room_with_box(42)) > 0.8


def test_edge_iou_moved_object_drops():
    assert edge_iou(room_with_box(20), room_with_box(90)) < 0.3


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} passed")
