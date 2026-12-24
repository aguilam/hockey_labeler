from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple

import numpy as np


class PointClass(IntEnum):
    CORNER = 0
    CENTER = 1
    FACEOFF = 2

@dataclass(slots=True)
class Point:
    class_id: int
    x: float
    y: float

class ImageData(NamedTuple):
    image_path: str
    points: list[Point]

@dataclass(slots=True)
class Letterbox:
    image: np.ndarray
    mask: np.ndarray
    offset: np.ndarray
    heatmap: np.ndarray