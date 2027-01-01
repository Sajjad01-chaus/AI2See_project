from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.index import Index
from src.previews import pack, unpack
from src.video import Frame


def test_preview_order_and_color_round_trip(tmp_path: Path) -> None:
    pictures = [pack(Image.new("RGB", (900, 1200), color)) for color in ("red", "blue")]
    ix = Index(
        "clip",
        2,
        [Frame("a", 0, 0), Frame("a", 0.5, 10)],
        np.eye(2, 512, dtype=np.float32),
        thumbnails=pictures,
    )
    ix.save(tmp_path)
    loaded = Index.load(tmp_path)
    assert loaded.thumbnails == pictures
    assert unpack(pictures[0]).shape == (640, 480, 3)
    assert unpack(pictures[0])[100, 100, 0] > 245
    assert unpack(pictures[1])[100, 100, 2] > 245
    ix.thumbnails = pictures[:1]
    with pytest.raises(ValueError, match="Preview"):
        ix.save(tmp_path)


def test_corrupt_preview_is_an_error() -> None:
    with pytest.raises(ValueError, match="Damaged"):
        unpack(b"broken")
