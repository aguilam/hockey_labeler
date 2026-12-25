import json
import pathlib

import cv2
import numpy as np
import timm
import timm.data
from torch.utils.data import DataLoader

from rink_pointer.train.dataset import RinkDataset
from rink_pointer.train.process import make_targets
from rink_pointer.train.schemas import ImageData, Letterbox, Point, PointClass

name_to_class = {
    "corner": PointClass.CORNER,
    "center": PointClass.CENTER,
    "faceoff": PointClass.FACEOFF,
}

def load_data() -> tuple[list[ImageData],list[ImageData],list[ImageData]]:
    val_matches: set[str] = {"robots-phantoms"}
    test_matches: set[str] = set()
    train_labels: list[ImageData] = []
    val_labels: list[ImageData] = []
    test_labels: list[ImageData] = []
    for json_label in pathlib.Path("annotation_data/labels").rglob("*.json"):
        with json_label.open() as f:
            label: dict = json.load(f)
        if label["status"] != "confirmed":
            continue
        folder = label["source"]["dataset_folder"]
        source_path = label["source"]["source_path"]
        points = [Point(class_id=name_to_class[p["class"]],x=float(p["x"]),y=float(p["y"])) for p in label["points"]]
        image = ImageData(image_path=source_path,points=points)
        if folder in val_matches:
            val_labels.append(image)
        elif folder in test_matches:
            test_labels.append(image)
        else:
            train_labels.append(image)
    print(f"val count: {len(val_labels)}\ntrain count: {len(train_labels)}")
    return train_labels,val_labels,test_labels

def box_data(data: ImageData) -> Letterbox:
    img = cv2.imread(data.image_path)
    h,w = img.shape[:2]
    scale = min(640 / w,640 / h)
    new_w = round(w * scale)
    new_h = round(h * scale)
    pad_x = (640 -new_w) // 2
    pad_y = (640 - new_h) // 2
    resized = cv2.resize(img,(new_w,new_h))
    canvas = np.zeros([640,640,3],dtype=np.uint8)
    canvas[pad_y : pad_y + new_h,pad_x : pad_x + new_w] = resized
    letterboxed_points: list[Point] = []
    for point in data.points:
        x = point.x * scale + pad_x
        y = point.y * scale + pad_y
        letterboxed_points.append(Point(point.class_id,x,y))
    mask,offset,heatmap = make_targets(letterboxed_points)
    return Letterbox(image=canvas,mask=mask,offset=offset,heatmap=heatmap)

def main():
    train, val, _ = load_data()
    train_boxes = [box_data(box) for box in train]
    val_boxes = [box_data(box) for box in val]
    model = timm.create_model("resnet34",pretrained=True)
    model_config = timm.data.resolve_model_data_config(model)
    mean = np.array(model_config["mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.array(model_config["std"], dtype=np.float32).reshape(3, 1, 1)
    train_dataset = RinkDataset(train_boxes,mean=mean,std=std)
    val_dataset = RinkDataset(val_boxes,mean=mean,std=std)
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0)
    val_loader= DataLoader(val_dataset, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(train_loader))
    print(batch)

if __name__ == "__main__":
    main()