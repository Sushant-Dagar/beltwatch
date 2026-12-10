"""Run the conveyor monitor on a camera, RTSP stream or video file.

  python -m beltwatch.run --source 0 --config configs/my_line.json --show
  python -m beltwatch.run --source rtsp://user:pass@cam/stream --config ... --log out/
  python -m beltwatch.run --source samples/conveyor_sim.mp4 --config configs/conveyor_sim.json --out out/demo.mp4

Live numbers are printed once a second as JSON (pipe them to a dashboard,
MQTT bridge or PLC gateway). Per-frame values and every counted object are
also written as CSV when --log is given.
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2

from .geometry import Config
from .pipeline import ConveyorMonitor


def main(argv=None):
    ap = argparse.ArgumentParser(description="Live object count, object speed and belt speed from a CCTV feed")
    ap.add_argument("--source", required=True, help="camera index, RTSP/HTTP URL or video file")
    ap.add_argument("--config", required=True, help="calibration JSON (see tools/calibrate.py)")
    ap.add_argument("--out", help="write the annotated video here")
    ap.add_argument("--log", help="folder for frames.csv and counted.csv")
    ap.add_argument("--show", action="store_true", help="open a preview window")
    ap.add_argument("--no-plane-view", action="store_true", help="leave out the top-down strip")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    cfg = Config.load(a.config)
    mon = ConveyorMonitor(cfg)
    src = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit("cannot open source %r" % a.source)
    is_file = isinstance(src, str) and os.path.isfile(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    writer = None
    flog = clog = None
    if a.log:
        os.makedirs(a.log, exist_ok=True)
        flog = csv.writer(open(os.path.join(a.log, "frames.csv"), "w", newline=""))
        flog.writerow(["t", "count", "belt_speed_mm_s", "belt_state", "belt_confidence", "objects_on_belt", "surface_moving_frac"])
        clog_fh = open(os.path.join(a.log, "counted.csv"), "w", newline="")
        clog = csv.writer(clog_fh)
        clog.writerow(["t", "track_id", "speed_mm_s"])
    n_events = 0
    t_start = time.monotonic()
    last_print = -1.0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # files: use the video clock so results do not depend on machine speed
        t = i / fps if is_file else time.monotonic() - t_start
        i += 1
        state, rect = mon.process(frame, t)

        if flog:
            flog.writerow([state["t"], state["count"], state["belt_speed_mm_s"], state["belt_state"],
                           state["belt_confidence"], len(state["objects"]), state["surface_moving_frac"]])
            for ev in mon.trk.events[n_events:]:
                clog.writerow([round(ev[0], 3), ev[1], round(ev[2], 1)])
            n_events = len(mon.trk.events)
        if not a.quiet and t - last_print >= 1.0:
            last_print = t
            print(json.dumps({k: state[k] for k in ("t", "count", "belt_speed_mm_s", "belt_state", "objects")}), flush=True)

        if a.out or a.show:
            vis = mon.draw(frame, rect, with_plane_view=not a.no_plane_view)
            if a.out:
                if writer is None:
                    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
                    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if a.show:
                cv2.imshow("beltwatch", vis)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    cap.release()
    if writer:
        writer.release()
    if clog:
        clog_fh.close()
    print(json.dumps({"final_count": mon.trk.count, "frames": i}))


if __name__ == "__main__":
    main()
