"""Click on a video's first frame to print x, y. Usage: python pick_lanes.py input.mp4"""
import sys
import cv2

ok, frame = cv2.VideoCapture(sys.argv[1]).read()
if not ok:
    sys.exit(f"Could not read {sys.argv[1]}")


def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        print(x, y)


cv2.imshow("Click lane edges, any key to quit", frame)
cv2.setMouseCallback("Click lane edges, any key to quit", on_click)
cv2.waitKey(0)
