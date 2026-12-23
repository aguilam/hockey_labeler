import json
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from scipy.cluster.vq import kmeans, vq

from constants import DATA_DIR

"""
def area_homography(data: pl.DataFrame):
    pts_dst = np.array([[0, 0], [640, 0], [640, 480], [0, 480]]).astype(np.float32)

    keypoints_data = pl.read_json(
        "output/keypoints_predictions_normalized.json"
    )
    video = cv2.VideoCapture("input/match.mp4")

    i = 0
    for _, row in keypoints_data.iterrows():
        video.set(cv2.CAP_PROP_POS_FRAMES, row["frame_offset"])
        ret, frame = video.read()
        if not ret or frame is None:
            continue

        pts_src = np.array([[81, 149], [567, 151], [640, 447], [0, 434]]).astype(
            np.float32
        )

        h, _ = cv2.findHomography(pts_src, pts_dst)

        im_dst = cv2.warpPerspective(frame, h, (800, 600))

        cv2.imwrite(f"output/images/area_homography_{i}.png", im_dst)
        i += 1
        if i > 20:
            break
    return im_dst


def normalized_keypoints_data():
    if Path(DATA_DIR  + "keypoints_predictions_normalized.json").exists():
        print("Skipping keypoints data normalization")
        print("Finished keypoints data normalization")
        return pl.read_parquet(
            DATA_DIR  + "keypoints_predictions_normalized.parquet"
        )
    keypoints_pointer_df = pl.read_parquet(DATA_DIR  + "keypoints_predictions.parquet")
    normalized_df = pl.json_normalize(
        keypoints_pointer_df["minecraft-hockey-rink-pointer"]
    )

    normalized_df["frame_offset"] = keypoints_pointer_df["frame_offset"]
    normalized_df["time_offset"] = keypoints_pointer_df["time_offset"]
    test = normalized_df.explode("predictions")
    test_non_null = test[test["predictions"].notna()].copy()

    test2 = pl.json_normalize(
        data=test_non_null["predictions"], meta=["time_offset", "frame_offset"]
    )
    test2["frame_offset"] = test_non_null["frame_offset"].values
    test2["time_offset"] = test_non_null["time_offset"].values
    test2["x_min"] = test2["x"] - test2["width"] / 2
    test2["y_min"] = test2["y"] - test2["height"] / 2
    test2["x_max"] = test2["x"] + test2["width"] / 2
    test2["y_max"] = test2["y"] + test2["height"] / 2
    test_final = test2
    test_final.to_parquet(
        DATA_DIR  + "keypoints_predictions_normalized.parquet",
    )
    print("Keypoints data normalized")
    return test_final
"""

def normalize_results_data() -> pl.DataFrame:
    print("Normalizing data...")
    if Path(DATA_DIR  + "box_predictions_normalized.parquet").exists():
        print("Skipping normalizing data")
        print("Data normalized")
        return pl.read_parquet(DATA_DIR  + "box_predictions_normalized.parquet")
    with open("output/box_predictions.json", "r") as file:
        data = json.load(file)
    normalized_df = pl.json_normalize(data["hockey-labeler-drbmv"]).with_columns(pl.Series("frame_offset",data["frame_offset"]),pl.Series("time_offset",data["time_offset"]))
    norm = (
        normalized_df
        .explode("predictions")
        .filter(pl.col("predictions")
        .is_not_null())
        .unnest("predictions")
        .select([
        "x", "y", "width", "height", "confidence", "class", "class_id",
        "detection_id", "frame_offset", "time_offset",
        ])
        .with_columns(
            (pl.col("x") - pl.col("width") / 2).alias("x_min"),
            (pl.col("y") - pl.col("height") / 2).alias("y_min"),
            (pl.col("x") + pl.col("width") / 2).alias("x_max"),
            (pl.col("y") + pl.col("height") / 2).alias("y_max"),
        )
    )
    norm.write_parquet(
        DATA_DIR  + "box_predictions_normalized.parquet"
    )
    print("Data normalized")
    return norm


def find_player_team(data: pl.DataFrame) -> pl.DataFrame:
    print("Starting guess player team...")
    if Path(DATA_DIR  + "data_with_players.parquet").exists():
        print("Skipping player team guessing")
        print("Finished guess player team")
        return pl.read_parquet(DATA_DIR  + "data_with_players.parquet")
    players = data.filter((pl.col("class") == "player") & pl.col("track_id").is_not_null()).sort(["track_id","frame_offset"])
    player_hsv = {}
    cap = cv2.VideoCapture("input/match.mp4")
    procent = len(players) / 100
    processed_rows = 0
    current_track: int | None = None
    track_crop_hsv: list[np.ndarray] = []
    def put_hsv():
        if current_track is not None and track_crop_hsv:
            player_hsv[current_track] = np.median(track_crop_hsv, axis=0)
    try:
        for track_id, frame_offset, y_min, y_max, x_min, x_max in players.select(["track_id", "frame_offset", "y_min", "y_max", "x_min", "x_max"]).iter_rows():
            track_id = int(track_id)
            if track_id != current_track:
                put_hsv()
                track_crop_hsv = []
                current_track = track_id
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_offset)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            crop = frame[
                int(y_min) : int(y_max),
                int(x_min) : int(x_max),
            ]
            if crop.size == 0:
                continue
            hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            median_hsv = np.median(hsv_crop.reshape(-1, 3), axis=0)
            track_crop_hsv.append(median_hsv)
            processed_rows += 1
            print(
                f"\rGuessed {round(processed_rows / procent)}% rows", flush=True, end=""
            )
        put_hsv()
    finally:
        cap.release()
    hsv_array = np.array(list(player_hsv.values()))
    if len(hsv_array) < 2:
        print("hsv array < 2 elements, teams not found")
        return data.with_columns(pl.lit(None, dtype=pl.Int8).alias("player_team"))
    hsv_norm = np.column_stack(
        [hsv_array[:, 0] / 179, hsv_array[:, 1] / 255, hsv_array[:, 2] / 255]
    )
    centroids_norm, _ = kmeans(hsv_norm, 2)
    labels, _ = vq(hsv_norm, centroids_norm)
    counts = np.bincount(labels)
    if counts[0] > counts[1]:
        team_map = {0: 1, 1: 2}
    else:
        team_map = {0: 2, 1: 1}
    teams = [team_map.get(l, 0) for l in labels]

    track_ids_list = list(player_hsv.keys())
    track_to_team = {track_ids_list[i]: teams[i] for i in range(len(teams))}

    result = data.with_columns(
        pl.when(pl.col("class") == "player")
        .then(pl.col("track_id")
        .replace_strict(track_to_team,default=None,return_dtype=pl.Int8))
        .alias("player_team")
    )
    result.write_parquet(
        DATA_DIR  + "data_with_players.parquet"
    )
    print("\nFinished guess player team")
    return result
