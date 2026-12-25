import cv2
import numpy as np
import torch

from rink_pointer.train.schemas import DatasetSample, Letterbox


class RinkDataset(torch.utils.data.Dataset):
    samples: list[Letterbox]
    imgsz: int
    stride: int
    sigma: float
    augment: bool
    mean: np.ndarray
    std: np.ndarray
    def __init__(self,samples: list[Letterbox],mean: np.ndarray, std:np.ndarray,imgsz: int = 640,stride: int = 4, sigma: float = 2.0, augment: bool = False):
        self.samples = samples
        self.imgsz = imgsz
        self.stride = stride
        self.sigma = sigma
        self.augment = augment
        self.mean = mean
        self.std = std
    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index) -> DatasetSample:
        sample: Letterbox =  self.samples[index]
        rgb_img = cv2.cvtColor(sample.image,cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb_img = rgb_img.transpose(2,0,1)
        image_norm = (rgb_img - self.mean) / self.std
        img = torch.from_numpy(np.ascontiguousarray(image_norm))
        mask = torch.from_numpy(sample.mask)
        offset = torch.from_numpy(sample.offset)
        heatmap = torch.from_numpy(sample.heatmap)
        return DatasetSample(image=img,mask=mask,offset=offset,heatmap=heatmap)
        

