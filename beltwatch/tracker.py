"""Tracking, counting and per-object speed.

Tracks live in millimetres on the belt plane. Each frame every track is
predicted forward by its own speed (or the belt's, until it has history), then
matched to detections with the Hungarian algorithm. Because prediction uses
the measured speed, the tracker keeps working when the belt slows or stops:
a stopped object is predicted to stay put, so it is not lost, not re-created
and not counted twice.

Counting is a virtual line across the belt. A track is counted once, the
first time its centre crosses the line moving downstream, and only after it
has been seen for a few frames (so a flicker of noise is never counted).
Tracks that disappear briefly (occlusion, a missed frame) coast on their
prediction and keep their "counted" flag.

Object speed is a least-squares slope of x over the last ~0.6 s, which is
much steadier than frame-to-frame differences.
"""
from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment


class Track:
    _next_id = 1

    def __init__(self, x, y, t, size, belt_speed):
        self.id = Track._next_id
        Track._next_id += 1
        self.hist = deque(maxlen=40)
        self.hist.append((t, x, y))
        self.x, self.y = x, y
        self.size = size
        self.v = belt_speed
        self.hits = 1
        self.misses = 0
        self.counted = False
        self.det = None
        self.first_x = x

    def predict(self, t):
        t0, x0, y0 = self.hist[-1]
        return x0 + self.v * (t - t0), y0

    def update(self, det_mm, t, det):
        x, y, size = det_mm
        self.hist.append((t, x, y))
        self.x, self.y, self.size = x, y, 0.7 * self.size + 0.3 * size
        self.hits += 1
        self.misses = 0
        self.det = det
        self._fit_speed(t)

    def _fit_speed(self, t_now, window=0.6):
        pts = [(t, x) for (t, x, _) in self.hist if t_now - t <= window]
        if len(pts) >= 4:
            ts = np.array([p[0] for p in pts])
            xs = np.array([p[1] for p in pts])
            ts = ts - ts.mean()
            denom = (ts ** 2).sum()
            if denom > 0:
                self.v = float((ts * (xs - xs.mean())).sum() / denom)


class CountingTracker:
    def __init__(self, count_line_mm, belt_length_mm, min_hits=4, max_misses=12):
        self.line = count_line_mm
        self.length = belt_length_mm
        self.min_hits = min_hits
        self.max_misses = max_misses
        self.tracks = []
        self.count = 0
        self.events = []          # (t, track_id, speed_mm_s) at crossing

    def step(self, dets_mm, dets, t, belt_speed, mmpp=1.0):
        preds = [tr.predict(t) for tr in self.tracks]
        matched_t, matched_d = set(), set()
        if self.tracks and dets_mm:
            cost = np.zeros((len(self.tracks), len(dets_mm)))
            for i, (px, py) in enumerate(preds):
                for j, (dx, dy, ds) in enumerate(dets_mm):
                    cost[i, j] = np.hypot(px - dx, (py - dy) * 1.5)
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                tr = self.tracks[i]
                gate = max(45.0, 0.45 * min(tr.size, dets_mm[j][2]))
                if cost[i, j] <= gate:
                    tr.update(dets_mm[j], t, dets[j])
                    matched_t.add(i)
                    matched_d.add(j)

        for i, tr in enumerate(self.tracks):
            if i not in matched_t:
                tr.misses += 1
                tr.det = None
                # coast: advance along the prediction so a re-appearing
                # object is still matched to this track
                tr.x = preds[i][0]

        # boxes (mm) of objects matched this frame: a leftover detection whose
        # centre sits inside one of them is a fragment of that object, not a
        # new one
        boxes = []
        for i in matched_t:
            d = self.tracks[i].det
            boxes.append((d.x0 * mmpp - 10, d.y0 * mmpp - 10, d.x1 * mmpp + 10, d.y1 * mmpp + 10))
        for j, d in enumerate(dets_mm):
            if j in matched_d:
                continue
            if any(b[0] <= d[0] <= b[2] and b[1] <= d[1] <= b[3] for b in boxes):
                continue
            # re-identify: a coasting track nearby (lost for a few frames, e.g.
            # a bad mask in one frame) takes it back, with a wider gate, so
            # the object keeps its id and its "counted" flag
            best, bd = None, 1e9
            for i, tr in enumerate(self.tracks):
                if i in matched_t or tr.misses == 0:
                    continue
                px, py = tr.predict(t)
                dist = np.hypot(px - d[0], (py - d[1]) * 1.5)
                if dist < max(90.0, 0.7 * tr.size) and dist < bd:
                    best, bd = i, dist
            if best is not None:
                self.tracks[best].update(d, t, dets[j])
                matched_t.add(best)
                continue
            self.tracks.append(Track(d[0], d[1], t, d[2], belt_speed))

        # counting: first downstream crossing of the line
        for tr in self.tracks:
            if tr.counted or tr.hits < self.min_hits or len(tr.hist) < 2:
                continue
            if tr.first_x < self.line and tr.hist[-1][1] >= self.line:
                tr.counted = True
                self.count += 1
                self.events.append((t, tr.id, tr.v))

        self.tracks = [tr for tr in self.tracks
                       if tr.misses <= self.max_misses and tr.x < self.length + 150]
        return self.tracks
