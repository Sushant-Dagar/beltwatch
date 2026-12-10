"""One-time calibration for a new camera position.

Opens the first frame of the source, you click the four belt corners and
type the real belt length and width (measure them with a tape once). It
writes the config file the monitor needs.

  python tools/calibrate.py --source 0 --out configs/my_line.json
  python tools/calibrate.py --source my_video.mp4 --out configs/my_line.json \
      --length 1200 --width 400

Click order: upstream-far, downstream-far, downstream-near, upstream-near
(the belt flows from the first click towards the second). Press r to redo,
Enter to save.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from beltwatch.geometry import BeltPlane, Config  # noqa: E402

NAMES = ["upstream-far", "downstream-far", "downstream-near", "upstream-near"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--length", type=float, help="belt length between the clicked corners, mm")
    ap.add_argument("--width", type=float, help="belt width, mm")
    ap.add_argument("--count-line", type=float, help="count line position from upstream edge, mm")
    ap.add_argument("--mm-per-px", type=float, default=2.0)
    a = ap.parse_args()

    src = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(src)
    for _ in range(5):                    # let live cameras settle exposure
        ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit("cannot read from %r" % a.source)

    pts = []

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([x, y])

    cv2.namedWindow("calibrate")
    cv2.setMouseCallback("calibrate", on_mouse)
    while True:
        vis = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(vis, tuple(p), 5, (0, 255, 255), -1)
            cv2.putText(vis, NAMES[i], (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        if len(pts) > 1:
            cv2.polylines(vis, [np.int32(pts)], len(pts) == 4, (0, 255, 255), 1)
        msg = "click: %s" % NAMES[len(pts)] if len(pts) < 4 else "Enter = save, r = redo"
        cv2.putText(vis, msg, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("calibrate", vis)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("r"):
            pts.clear()
        elif k in (13, 10) and len(pts) == 4:
            break
        elif k == 27:
            sys.exit("cancelled")
    cv2.destroyAllWindows()

    length = a.length or float(input("Belt length between the clicked corners (mm): "))
    width = a.width or float(input("Belt width (mm): "))
    cfg = Config(corners=pts, belt_length_mm=length, belt_width_mm=width,
                 count_line_mm=a.count_line, mm_per_px=a.mm_per_px)
    cfg.save(a.out)
    rect = BeltPlane(cfg).rectify(frame)
    prev = os.path.splitext(a.out)[0] + "_rectified.png"
    cv2.imwrite(prev, rect)
    print("saved %s  (check %s: the belt should look flat, top-down, flowing left to right)" % (a.out, prev))


if __name__ == "__main__":
    main()
