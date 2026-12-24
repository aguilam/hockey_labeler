from math import ceil, exp, floor

import numpy as np

from rink_pointer.train.schemas import Point


def make_targets(points: list[Point], imgsz: int = 640, stride: int = 4, sigma: float = 2.0) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    size = imgsz // stride
    heatmap = np.zeros((3,size,size), dtype=np.float32)
    mask = np.zeros((3,size,size), dtype=bool)
    offset = np.zeros((6,size,size), dtype=np.float32)
    r = ceil(3 * sigma)
    for point in points:
        class_id = point.class_id
        nx = point.x / stride
        ny = point.y / stride
        fx = floor(nx)
        fy = floor(ny)
        if fx >= size or fx < 0 or fy < 0 or fy >= size:
            continue
        xo = nx - fx
        yo = ny - fy
        mask[class_id, fy,fx] = True
        heatmap[class_id, fy,fx] = 1
        for j in range(max(0,fy - r),min(size,fy + r + 1)):
            for i in range(max(0,fx - r),min(size ,fx + r + 1)):
                dx = i - fx
                dy = j -fy
                gauss = exp(-(dx * dx + dy * dy) / (2 * sigma * sigma))
                heatmap[class_id,j,i] = max(heatmap[class_id,j,i],gauss)
        offset[2 * class_id,fy,fx] = xo
        offset[2 * class_id + 1,fy,fx] = yo
    return mask,offset,heatmap