import numpy as np
import pytest

from src.objects import Region, color_supported, top_region


def test_boxes_clip_to_real_image_excluding_padding() -> None:
    pred = np.array([[4, 6, 12, 10, 0.8, 0.2], [42, 30, 4, 5, 0.1, 0.9]], np.float32)
    assert top_region(pred.T, 60, 10).box == (0, 1, 10, 10)
    pred[0, 1] = 20
    assert top_region(pred.T, 60, 10).confidence == 0
    pred[0, 1] = np.nan
    with pytest.raises(ValueError, match="detector"):
        top_region(pred.T, 60, 10)


def test_background_color_cannot_verify_a_confident_detection() -> None:
    rgb = np.zeros((60, 60, 3), np.uint8)
    rgb[:, :30, 0] = 255
    rgb[:, 30:, 2] = 255
    region = Region(0.7, (30, 0, 60, 60))
    assert color_supported(rgb, "blue", region)
    assert not color_supported(rgb, "red", region)
    assert color_supported(rgb, "red", Region(0.01, region.box))
