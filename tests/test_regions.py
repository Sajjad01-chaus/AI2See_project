from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.index import Index
from src.regions import VIEWS, tiles
from src.video import Frame


@pytest.mark.parametrize("size", [(1920, 1080), (1920, 1072), (121, 317), (801, 201)])
def test_tiles_preserve_detail_at_outer_edge(size: tuple[int, int]) -> None:
    image = Image.new("L", size)
    w, h = size
    image.putpixel((w - 1, h - 1), 255)
    views = list(tiles(image))
    assert len(views) == VIEWS
    assert views[-1].getpixel((views[-1].width - 1, views[-1].height - 1)) == 255
    assert views[-1].width < w or views[-1].height < h


def test_index_keeps_regions_bound_to_their_frames(tmp_path: Path) -> None:
    frames = [Frame("indoors", 0.0, 0), Frame("outside", 0.0, 0)]
    vectors = np.eye(2, 512, dtype=np.float32)
    crops = np.repeat(vectors[:, None, :], VIEWS, axis=1)
    db = Index("clip", 2, frames, vectors, regions=crops)
    db.save(tmp_path)
    loaded = Index.load(tmp_path)
    assert loaded.frames == frames
    np.testing.assert_array_equal(loaded.regions, crops)
    db.regions = crops[:1]
    with pytest.raises(ValueError, match="align"):
        db.save(tmp_path)
    np.testing.assert_array_equal(Index.load(tmp_path).regions, crops)
