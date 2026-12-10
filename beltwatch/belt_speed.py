"""Belt speed from the belt's own surface texture.

Objects can slip, roll or be held by a guide, so object speed is not belt
speed. Instead, corner features on the bare belt (scuffs, seams, dirt) are
tracked between frames with pyramidal Lucas-Kanade optical flow in the
rectified plane, with every object masked out. The median horizontal shift
of those points is the belt's travel for that frame.

Each frame is brightness-normalised first, so lighting drift or flicker does
not look like motion. If the belt is too clean to give enough points, the
estimate falls back to the median speed of the tracked objects and is marked
as low confidence.
"""
from collections import deque

import cv2
import numpy as np


class BeltSpeedEstimator:
    def __init__(self, mm_per_px, stop_speed, min_points=10):
        self.mm_per_px = mm_per_px
        self.stop_speed = stop_speed
        self.min_points = min_points
        self.buf = deque(maxlen=5)              # recent (gray, free-mask, t)
        self.raw = deque(maxlen=5)
        self.speed = 0.0
        self.confidence = "none"
        self.history = deque(maxlen=1500)       # (t, speed) for the nominal speed
        self.n_points = 0
        self.moving_frac = 0.0

    @staticmethod
    def _normalise(gray, mask):
        m = cv2.mean(gray, mask=mask)[0] or 1.0
        g = gray.astype(np.float32) * (128.0 / m)
        return np.clip(g, 0, 255).astype(np.uint8)

    def update(self, rect_bgr, belt_free_mask, t, object_speeds=None):
        gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)
        gray = self._normalise(gray, belt_free_mask)
        meas = None
        if self.buf:
            # Compare with a frame far enough back that the belt has moved
            # ~6 px. At low speed a 1-frame step is only a pixel or two, and
            # compression smear then biases the estimate low.
            if self.history:
                ppf = abs(self.speed) * max(t - self.buf[-1][2], 1e-3) / self.mm_per_px
                k = int(np.clip(np.ceil(6.0 / max(ppf, 1.5)), 1, len(self.buf)))
            else:
                k = 1
            self.prev, self.prev_mask, self.prev_t = self.buf[-k]
        if self.buf and t > self.prev_t:
            dt = t - self.prev_t
            pts = cv2.goodFeaturesToTrack(self.prev, maxCorners=140, qualityLevel=0.01,
                                          minDistance=6, mask=self.prev_mask, blockSize=7)
            self.n_points = 0
            self.moving_frac = 0.0
            if pts is not None and len(pts) >= self.min_points:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, pts, None, winSize=(21, 21), maxLevel=3,
                                                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
                back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, nxt, None, winSize=(21, 21), maxLevel=3)
                fb = np.linalg.norm((back - pts).reshape(-1, 2), axis=1)
                d = (nxt - pts).reshape(-1, 2)
                ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.7) & (np.abs(d[:, 1]) < 2.5)
                self.n_points = int(ok.sum())
                if self.n_points >= self.min_points:
                    dx = d[ok, 0]
                    # Some points never move even on a running belt: lens
                    # dirt, glare, and patches the video codec "freezes" on
                    # low-detail surfaces. So look for a group of points that
                    # move together, instead of a plain median over all.
                    mov = np.abs(dx) > 0.35
                    self.moving_frac = float(mov.mean())
                    if mov.sum() >= self.min_points and self.moving_frac >= 0.5:
                        meas = self._mode(dx[mov]) * self.mm_per_px / dt
                    elif self.moving_frac < 0.12:
                        meas = 0.0          # the surface is genuinely still
                    # in between: too many frozen points to trust either way
            source = "texture" if meas is not None else None
            # Cross-check with the objects. Objects cannot travel together on
            # a stopped belt, so if the surface reads "stopped" (or nothing)
            # while tracked objects are clearly moving, trust the objects.
            # Also when only a small share of surface points move (dim light,
            # codec freezing) and two or more objects agree on another speed.
            obj = [v for v in (object_speeds or []) if abs(v) > 2 * self.stop_speed]
            if obj:
                ov = float(np.median(obj))
                agree = len(obj) >= 2 and (max(obj) - min(obj)) <= 0.2 * abs(ov) + 10
                if meas is None or abs(meas) < self.stop_speed:
                    meas, source = ov, "objects"
                elif agree and self.moving_frac < 0.6 and abs(meas - ov) > 0.15 * abs(ov):
                    meas, source = ov, "objects"
            if meas is None and self.history:
                meas, source = self.speed, "held"
            if meas is not None:
                self.confidence = source
            if meas is not None:
                self.raw.append(meas)
                m = float(np.median(self.raw))
                self.speed = 0.6 * self.speed + 0.4 * m if self.history else m
                if abs(self.speed) < self.stop_speed and abs(m) < self.stop_speed:
                    self.speed = 0.0
                self.history.append((t, self.speed))
        self.buf.append((gray, belt_free_mask, t))
        return self.speed

    @staticmethod
    def _mode(dx):
        """Peak of the motion histogram, refined by the median around it.
        Partly frozen points drag a plain median low; the peak does not."""
        lo, hi = np.percentile(dx, 2), np.percentile(dx, 98)
        if hi - lo < 0.5:
            return float(np.median(dx))
        bins = np.arange(lo, hi + 0.25, 0.25)
        h, e = np.histogram(dx, bins=bins)
        h = np.convolve(h, [1, 2, 1], mode="same")
        c = 0.5 * (e[np.argmax(h)] + e[np.argmax(h) + 1])
        near = dx[np.abs(dx - c) < 0.8]
        return float(np.median(near)) if len(near) else c

    def nominal(self):
        """Typical running speed recently (90th percentile of the last minute)."""
        if len(self.history) < 10:
            return None
        t_now = self.history[-1][0]
        v = [s for (t, s) in self.history if t_now - t <= 60]
        return float(np.percentile(v, 90))

    def state(self):
        if self.confidence == "none":
            return "WARMING UP"
        if abs(self.speed) < self.stop_speed:
            return "STOPPED"
        nom = self.nominal()
        if nom and nom > self.stop_speed and self.speed < 0.7 * nom:
            return "SLOWED"
        return "RUNNING"
