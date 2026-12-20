from typing import cast

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


def build_heatmap(data: pd.DataFrame, heatmap_name: str):
    bboxes = []
    for _, row in data.itertuples():
        bboxes.append(
            [
                row["x"],
                row["y_max"],
                row["width"],
                row["height"],
            ]
        )
    feet_points = data[["x","y_max","width","height"]].to_numpy(dtype=np.float64)

    H, _, _ = np.histogram2d(
        feet_points[:, 0],
        feet_points[:, 1],
        bins=(256, 256),
        range=[[0, 640], [0, 480]],
    )
    H_smooth = gaussian_filter(H.T, sigma=2)
    H_log = np.log1p(H_smooth)
    H_norm = H_log / H_log.max() * 255
    H_uint8 = H_norm.astype(np.uint8)
    color_map = cv2.applyColorMap(H_uint8, cv2.COLORMAP_HOT)
    overlay_image = cv2.resize(color_map, (640, 480), interpolation=cv2.INTER_LINEAR)
    court_photo = cv2.imread("input/overlay_image.png")
    court_photo_resized = cv2.resize(court_photo, (640, 480))
    dst = cv2.addWeighted(court_photo_resized, 0.6, overlay_image, 0.4, 0.0)
    cv2.imwrite(f"output/image/{heatmap_name}.png", dst)


def build_trajectory(trajectories: list):
    overlay_img = np.zeros((480, 640, 3), np.uint8)
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    out = cv2.VideoWriter("output/video/Trajectory.mp4", fourcc, 30, (640, 480))

    court_photo = cv2.imread("input/overlay_image.png")
    court_photo_resized = cv2.resize(court_photo, (640, 480))

    last_point: tuple[float,float] | None = None
    for _, points in enumerate(trajectories):
        if last_point:
            x_prev, y_prev = last_point
            _, x_first, y_first, _, _ = points[0]
            cv2.line(
                overlay_img,
                (int(x_prev), int(y_prev)),
                (int(x_first), int(y_first)),
                (0, 255, 0),
                2,
            )
        for i in range(1, len(points)):
            _, x_prev, y_prev, _, _ = points[i - 1]
            _, x_cur, y_cur, _, _ = points[i]
            cv2.line(
                overlay_img,
                (int(x_prev), int(y_prev)),
                (int(x_cur), int(y_cur)),
                (0, 255, 0),
                2,
            )
        for _, x, y, _, _ in points:
            cv2.circle(overlay_img, (int(x), int(y)), 4, (0, 0, 255), -1)

        dst = cv2.addWeighted(court_photo_resized, 0.6, overlay_img, 0.4, 0.0)
        out.write(dst)
        last_point = points[-1][1:3]
        cv2.imwrite("output/image/trajectory.png", dst)
    out.release()


def build_video_visualization(data: pd.DataFrame):
    colors = [(0, 0, 0), (0, 0, 255), (0, 225, 255), (255, 225, 100), (0, 255, 0)]
    teams = ["", "Gamblers", "Ghosts"]
    video = cv2.VideoCapture("input/match.mp4")
    video_out = cv2.VideoWriter(
        "output/video/final_video.mp4",
        cv2.VideoWriter.fourcc(*"mp4v"),
        30,
        frameSize=(640, 480),
    )
    for key, group in data.groupby("frame_offset"):
        video.set(cv2.CAP_PROP_POS_FRAMES, cast(int, key))  # ty: ignore[invalid-argument-type]
        ret, frame = video.read()
        shapes = np.zeros_like(frame, np.uint8)
        boxes_to_draw: list[tuple[int, int, int, int, tuple[int, int, int]]] = []
        if not ret or frame is None:
            continue
        for class_id, mask_points,x_min,x_max,y_min,y_max in zip(
            group["class_id"],
            group["mask_points"],
            group["x_min"],
            group["x_max"],
            group["y_min"],
            group["y_max"],
        ):
            box_color = colors[int(class_id)]
            if isinstance(mask_points, list) and mask_points:
                pts = [np.array(polygon, dtype=np.int32) for polygon in mask_points]
                cv2.fillPoly(shapes, pts, box_color)
            else:
                x1, y1, x2, y2 = int(x_min), int(y_min), int(x_max), int(y_max)
                cv2.rectangle(shapes, (x1, y1), (x2, y2), box_color, -1)
                boxes_to_draw.append((x1, y1, x2, y2, box_color))
        alpha = 0.4
        blended = cv2.addWeighted(frame, 1.0 - alpha, shapes, alpha, 0.0)
        mask = cv2.cvtColor(shapes, cv2.COLOR_BGR2GRAY) > 0
        dst = np.where(mask[:, :, None], blended, frame).astype(np.uint8)
        for x1, y1, x2, y2, box_color in boxes_to_draw:
            cv2.rectangle(dst, (x1, y1), (x2, y2), box_color, 2)
        for track_id, cls, player_team, x_min, y_min in zip(
            group["track_id"],
            group["class"],
            group["player_team"],
            group["x_min"],
            group["y_min"],
        ):            
            class_title = (
                f"#{track_id}{cls} {teams[player_team]}"
                if cls == "player" and pd.notna(player_team)
                else cls
            )
            cv2.putText(
                dst,
                class_title,
                (x_min, y_min - 10),
                cv2.FONT_HERSHEY_COMPLEX,
                fontScale=0.3,
                color=(0, 0, 0),
            )
        video_out.write(dst)
    video.release()
    video_out.release()
