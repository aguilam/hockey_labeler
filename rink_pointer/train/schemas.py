from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple

import numpy as np
import torch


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

class DatasetSample(NamedTuple):
    image: torch.Tensor
    mask: torch.Tensor
    offset: torch.Tensor
    heatmap: torch.Tensor