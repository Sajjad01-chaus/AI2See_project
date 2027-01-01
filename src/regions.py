from collections.abc import Iterator, Sequence
from itertools import batched

import numpy as np
from PIL import Image

from .encoder import Images, Matrix

COLUMNS = 3
ROWS = 2
VIEWS = COLUMNS * ROWS


def tiles(image: Image.Image) -> Iterator[Image.Image]:
    """Cover a landscape or portrait frame, including both outer edges."""
    w, h = image.size
    cols, rows = (COLUMNS, ROWS) if w >= h else (ROWS, COLUMNS)
    side = min(w, h, max(round(0.68 * min(w, h)), (max(w, h) + 2) // 3))
    width = max(side, (w + cols - 1) // cols)
    height = max(side, (h + rows - 1) // rows)
    for row in range(rows):
        y = round(row * (h - height) / (rows - 1))
        for col in range(cols):
            x = round(col * (w - width) / (cols - 1))
            yield image.crop((x, y, x + width, y + height))


def encode_tiles(images: Sequence[Image.Image], encoder: Images, batch_size: int) -> Matrix:
    crops = (tile for im in images for tile in tiles(im))
    rows = np.concatenate([encoder.encode(chunk) for chunk in batched(crops, batch_size)])
    return np.asarray(rows.reshape(len(images), VIEWS, -1), dtype=np.float32)
