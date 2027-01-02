"""Count vehicles per lane in a fixed-camera road video.

Usage: python lane_counter.py input.mp4 output.mp4
"""
import csv
import sys

import cv2
import numpy as np
from ultralytics import YOLO

# Lane lines for input.mp4, left to right. Each line is two points: (x1, y1, x2, y2).
# For a new camera, pick two points on each lane marking and replace these.
LINES = [
    (280, 362, 0, 674),
    (517, 198, 390, 438),
    (622, 213, 597, 405),
    (734, 213, 784, 410),
    (845, 219, 976, 422),
    (746, 6, 1122, 386),
]
TOP = 180          # ignore vehicles above this row (too small to place in a lane)
COUNT_Y = 420      # a vehicle is counted when its bottom edge crosses this row
VEHICLES = [2, 3, 5, 7]  # COCO classes: car, motorcycle, bus, truck


def x_on_line(line, y):
    x1, y1, x2, y2 = line
    return x1 + (y - y1) * (x2 - x1) / (y2 - y1)


def find_lane(x, y):
    """Return the lane number (1 = leftmost) for a road point, or None."""
    edges = [x_on_line(line, y) for line in LINES]
    for i in range(len(edges) - 1):
        if edges[i] <= x < edges[i + 1]:
            return i + 1
    return None


def main(source, target):
    n_lanes = len(LINES) - 1
    totals = [0] * n_lanes
    last_y, counted, rows = {}, set(), []

    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(target, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    model = YOLO("yolo11n-seg.pt")

    frame_no = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = model.track(frame, persist=True, classes=VEHICLES, conf=0.25,
                             imgsz=960, tracker="bytetrack.yaml", verbose=False)[0]
        now = [0] * n_lanes
        overlay = frame.copy()

        if result.boxes.id is not None and result.masks is not None:
            for box, vid, mask in zip(result.boxes.xyxy.tolist(),
                                      result.boxes.id.int().tolist(),
                                      result.masks.xy):
                # The bottom centre of the box is roughly where the vehicle touches the road.
                x, y = (box[0] + box[2]) / 2, box[3]
                lane = find_lane(x, y)
                if lane is None or y < TOP:
                    continue
                now[lane - 1] += 1
                # Count each ID once, when it moves from one side of the line to the other.
                if vid not in counted and (last_y.get(vid, y) < COUNT_Y) != (y < COUNT_Y):
                    counted.add(vid)
                    totals[lane - 1] += 1
                    rows.append([round(frame_no / fps, 2), vid, lane])
                last_y[vid] = y
                if len(mask):
                    cv2.fillPoly(overlay, [mask.astype(np.int32)], (0, 200, 0))
                cv2.putText(frame, f"L{lane}", (int(box[0]), int(box[1]) - 6), 0, 0.6, (0, 255, 255), 2)

        frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)
        for line in LINES:
            cv2.line(frame, (int(x_on_line(line, TOP)), TOP),
                     (int(x_on_line(line, size[1])), size[1]), (255, 120, 0), 2)
        cv2.line(frame, (int(x_on_line(LINES[0], COUNT_Y)), COUNT_Y),
                 (int(x_on_line(LINES[-1], COUNT_Y)), COUNT_Y), (0, 0, 255), 2)
        for i in range(n_lanes):
            cv2.putText(frame, f"Lane {i + 1}: now {now[i]}  total {totals[i]}",
                        (930, 40 + 28 * i), 0, 0.7, (255, 255, 255), 2)
        out.write(frame)
        frame_no += 1

    cap.release()
    out.release()
    with open("counts.csv", "w", newline="") as f:
        csv.writer(f).writerows([["time_s", "vehicle_id", "lane"], *rows])
    print("Vehicles per lane:", totals, "total:", sum(totals))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
