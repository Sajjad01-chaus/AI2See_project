from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.colors import HUES, vivid
from src.index import Index
from src.video import Frame


def test_color_support_needs_saturated_pixels_and_handles_red_wrap() -> None:
    assert not vivid(Image.new("RGB", (480, 270), "white")).any()
    red = vivid(Image.new("RGB", (480, 270), (255, 0, 12)))
    assert red[0] == 64
    assert red[tuple(HUES).index("yellow")] == 0


def test_index_keeps_color_counts_aligned(tmp_path: Path) -> None:
    colors = vivid(Image.new("RGB", (480, 270), "yellow"))[None, :]
    index = Index("clip", 2, [Frame("road", 0, 0)], np.eye(1, 512, dtype=np.float32), vivid=colors)
    index.save(tmp_path)
    np.testing.assert_array_equal(Index.load(tmp_path).vivid, colors)
    colors[0, 0] = np.nan
    with pytest.raises(ValueError, match="color"):
        index.save(tmp_path)
