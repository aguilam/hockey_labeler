import json
import pathlib

import cv2
import numpy as np


def load_data():
    val_matches: set[str] = {"robots-phantoms"}
    test_matches: set[str] = set()
    train_labels: list[tuple[str,list[dict]]] = []
    val_labels: list[tuple[str,list[dict]]] = []
    for json_label in pathlib.Path("annotation_data/labels").rglob("*.json"):
        with json_label.open() as f:
            label: dict = json.load(f)
        if label["status"] != "confirmed":
            continue
        folder = label["source"]["dataset_folder"]
        source_path = label["source"]["source_path"]
        points = label["points"]
        if folder in val_matches:
            val_labels.append((source_path,points))
        elif folder in test_matches:
            pass
        else:
            train_labels.append((source_path,points))
    print(f"val count: {len(val_labels)}\ntrain count: {len(train_labels)}")
    return train_labels

def test_data(data: list[tuple[str,list[dict]]]):
    path,points = data[-20]
    img = cv2.imread(path)
    h,w = img.shape[:2]
    scale = min(640 / w,640 / h)
    new_w = round(w * scale)
    new_h = round(h * scale)
    pad_x = (640 -new_w) // 2
    pad_y = (640 - new_h) // 2
    colors = {
        "corner": (0, 0, 255),  
        "center": (255, 0, 0),  
        "faceoff": (0, 255, 0), 
    }
    resized = cv2.resize(img,(new_w,new_h))
    canvas = np.zeros([640,640,3],dtype=np.uint8)
    canvas[pad_y : pad_y + new_h,pad_x : pad_x + new_w] = resized
    for point in points:
        point_x = round(point["x"] * scale + pad_x)
        point_y = round(point["y"] * scale + pad_y)
        cv2.circle(canvas,[point_x,point_y],10,colors[point["class"]],-1)
    cv2.imshow("test",canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
def main():
    data = load_data()
    test_data(data)
if __name__ == "__main__":
    main()