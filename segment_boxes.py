from pathlib import Path

import cv2
import numpy as np
import polars as pl
from PIL import Image
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

from constants import DATA_DIR


def segment_objects(data: pl.DataFrame) -> pl.DataFrame:
    print("Starting object segmentation...")
    if Path(DATA_DIR  + "segmented_data.parquet").exists():
        print("Skipping objects segmentation")
        return pl.read_parquet(DATA_DIR  + "segmented_data.parquet")
    filteredData =  data.filter(~pl.col("class").is_in(["scoreboard","goal"]))
    
    video = cv2.VideoCapture("input/match.mp4")
    model = build_sam3_image_model(
        bpe_path="sam3_assets/bpe_simple_vocab_16e6.txt.gz",
        device="cuda",
        eval_mode=True,
        checkpoint_path="sam3.pt",
        load_from_HF=False,
    )
    processor = Sam3Processor(model, device="cuda")
    procent = 1000 / 100
    processed_rows = 0
    objects_point = []

    last_fo, last_frame = None, None

    for row in filteredData.iter_rows(named=True):
        fo = int(row["frame_offset"])
        if fo != last_fo:
            video.set(cv2.CAP_PROP_POS_FRAMES, fo)
            ret, fr = video.read()
            if not ret or fr is None:
                continue
            last_fo, last_frame = fo, fr
        frame = last_frame
        if frame is None:
            continue
        x1 = int(row["x_min"]) - 5
        y1 = int(row["y_min"]) - 5
        x2 = int(row["x_max"]) + 5
        y2 = int(row["y_max"]) + 5

        h_full, w_full = frame.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w_full, x2)
        y2 = min(h_full, y2)

        crop = frame[y1:y2, x1:x2].copy()
        if crop.size == 0:
            continue

        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        cx_abs = float(row["x"])
        cy_abs = float(row["y"])
        box_w_abs = float(row["width"])
        box_h_abs = float(row["height"])

        crop_h, crop_w = crop.shape[:2]
        cx_rel = (cx_abs - x1) / crop_w
        cy_rel = (cy_abs - y1) / crop_h
        nw = box_w_abs / crop_w
        nh = box_h_abs / crop_h
        box_norm = [cx_rel, cy_rel, nw, nh]
        pil_crop = Image.fromarray(crop_rgb)

        state = processor.set_image(pil_crop)
        state = processor.add_geometric_prompt(box=box_norm, label=True, state=state)
        state = processor.set_text_prompt(prompt="Central object", state=state)

        masks = (state["masks"].cpu().numpy() * 255).astype(np.uint8)
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0, :, :]

        if masks.ndim == 2:
            masks = masks[None, ...]

        points = []
        for i in range(masks.shape[0]):
            m = masks[i]
            if m.ndim == 3:
                if m.shape[2] == 1:
                    m = m[..., 0]
                elif m.shape[2] in (3, 4):
                    m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
                else:
                    m = m[..., 0]
            _, m = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(
                m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for c in contours:
                if c.shape[0] < 3:
                    continue
                normalized_points = []
                for point in c:
                    x, y = point[0]
                    normalized_points.append([x + x1, y + y1])
                points.append(normalized_points)
        objects_point.append([row["detection_id"], points])
        processed_rows += 1
        if processed_rows > 1000:
            break
        print(
            f"\r Segmented {round(processed_rows / procent)}% objects",
            flush=True,
            end="",
        )
    video.release()
    pointed_pd = pl.DataFrame(
        objects_point, 
        orient="row",
        schema={
            "detection_id": data.schema["detection_id"],
            "mask_points": pl.List(pl.List(pl.List(pl.Int64)))
        }
    ).unique(subset="detection_id", keep="first")
    merged_pd = data.join(pointed_pd, on="detection_id", how="left",validate="m:1")
    merged_pd.write_parquet(DATA_DIR  + "segmented_data.parquet")
    print("\nFinished segments objects")
    return merged_pd
