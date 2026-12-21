from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from ultralytics.engine.results import Boxes
from ultralytics.trackers import BYTETracker

from schemes import TRAJECTORIES_SCHEMA


def numpy_iou_box(box_a, box_b) -> float:
    box_a = np.array(box_a)
    box_b = np.array(box_b)

    x_min = max(box_a[0], box_b[0])
    y_min = max(box_a[1], box_b[1])
    x_max = min(box_a[2], box_b[2])
    y_max = min(box_a[3], box_b[3])

    intersection_area = max(0, x_max - x_min) * max(0, y_max - y_min)

    box_a_area = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    box_b_area = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])

    union_area = (box_a_area + box_b_area) - intersection_area

    return intersection_area / union_area if union_area > 0 else 0.0


def track_object_id(data: pl.DataFrame) -> pl.DataFrame:
    print("Starting object tracking...")
    if Path("output/tracked_data.parquet").exists():
        print("Skipping object tracking")
        print("Finished object tracking")
        return pl.read_parquet("output/tracked_data.parquet")
    filtered_df = data.drop("class")
    grouped_df = (filtered_df
        .sort(by="frame_offset")
        .partition_by("frame_offset",maintain_order=True,include_key=False,as_dict=True)
    )
    args = Namespace(track_buffer=60, track_high_thresh=0.6, track_low_thresh=0.1)
    _default_args = {
        "match_thresh": 0.5,
        "max_time_lost": 120,
        "new_track_thresh": 0.6,
        "fuse_score": False,
        "track_tentative": False,
        "use_byte": True,
    }

    for k, v in _default_args.items():
        if not hasattr(args, k):
            setattr(args, k, v)
    tracker = BYTETracker(args, frame_rate=20)
    tracking_results: defaultdict[int, list[tuple[np.ndarray, str]]] = defaultdict(list)
    procent = len(grouped_df) / 100
    tracked_frames = 0
    for (frame_id,), group in grouped_df.items():
        if group.is_empty():
            continue

        if "confidence" not in group.columns:
            group = group.with_columns(pl.lit(1.0,dtype=pl.Float64).alias("confidence"))

        arr = (
           group.select(["x_min", "y_min", "x_max", "y_max", "confidence", "class_id"])
           .to_numpy()
           .astype(np.float32)
        )
        results = Boxes(arr, (480, 640))
        tracker_tracks = tracker.update(results)
        if tracker_tracks is not None and len(tracker_tracks) > 0:
            boxes = arr[:,:4].astype(np.float64)
            d_ids = group["detection_id"].to_list()
            area_boxes = (boxes[:,2] - boxes[:,0]) * (boxes[:,3] - boxes[:,1])
            for track in tracker_tracks:
                x1,y1,x2,y2 = track[:4]
                ix1 = np.maximum(boxes[:,0],x1)
                iy1 = np.maximum(boxes[:,1],y1)
                ix2 = np.minimum(boxes[:,2],x2)
                iy2 = np.minimum(boxes[:,3],y2)
                inter = np.maximum(0.0,ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                area_track = (x2 -x1) * (y2 - y1)
                union = area_boxes + area_track - inter
                iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
                for idx in np.flatnonzero(iou > 0.8):
                    tracking_results[int(frame_id)].append((track, d_ids[int(idx)]))
        tracked_frames += 1
        print(
            f"\rTracked {round(tracked_frames / procent)}% frames", flush=True, end=""
        )

    trajectories: list[tuple[int, float, float, int, float, str]] = []
    for frame, tracks in tracking_results.items():
        for track, detection_id in tracks:
            x1, y1, x2, y2, track_id, conf, *_ = track
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            trajectories.append(
                (
                    frame,
                    float(center_x),
                    float(center_y),
                    int(track_id),
                    conf,
                    detection_id,
                )
            )
    results_df = pl.DataFrame(
        trajectories,
        schema=TRAJECTORIES_SCHEMA
    )
    merged_df = data.join(results_df[["detection_id", "track_id"]], on="detection_id", how="left")
    merged_df.write_parquet("output/tracked_data.parquet")
    print("\nFinished object tracking")
    return merged_df
