"""Frame-by-frame pipeline: rectify -> detect -> belt speed -> track/count -> draw."""
import time

import cv2
import numpy as np

from .belt_speed import BeltSpeedEstimator
from .detector import BeltObjectDetector
from .geometry import BeltPlane, Config
from .tracker import CountingTracker

GREEN = (80, 220, 80)
AMBER = (40, 180, 255)
RED = (60, 60, 235)
WHITE = (240, 240, 240)
CYAN = (230, 210, 60)


class ConveyorMonitor:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.plane = BeltPlane(cfg)
        s = cfg.mm_per_px
        self.det = BeltObjectDetector(s, cfg.min_object_mm, cfg.detect_thresh, cfg.edge_margin_mm)
        self.belt = BeltSpeedEstimator(s, cfg.stop_speed_mm_s)
        self.trk = CountingTracker(self.plane.count_line_mm, cfg.belt_length_mm)
        k = max(3, int(round(20 / s)) | 1)
        self.k_free = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self.last = {}
        self._fps = None
        self._tick = None

    def process(self, frame, t):
        t0 = time.perf_counter()
        s = self.cfg.mm_per_px
        rect = self.plane.rectify(frame)
        dets = self.det.detect(rect)
        dets_mm = [(d.cx * s, d.cy * s, (d.x1 - d.x0) * s) for d in dets]

        # bare-belt mask for the belt-speed estimate: everything except
        # (slightly grown) objects and the outer few pixels
        free = cv2.bitwise_not(cv2.dilate(self.det.mask, self.k_free))
        free[:3] = 0
        free[-3:] = 0
        free[:, :3] = 0
        free[:, -3:] = 0

        obj_speeds = [tr.v for tr in self.trk.tracks if tr.hits >= 6 and tr.misses == 0]
        belt_v = self.belt.update(rect, free, t, obj_speeds)
        tracks = self.trk.step(dets_mm, dets, t, belt_v, s)

        dt = time.perf_counter() - t0
        self._fps = 1.0 / dt if self._fps is None else 0.9 * self._fps + 0.1 / max(dt, 1e-6)
        on_belt = [tr for tr in tracks if tr.misses == 0 and tr.hits >= 3]
        self.last = dict(
            t=round(t, 3), count=self.trk.count, belt_speed_mm_s=round(belt_v, 1),
            belt_state=self.belt.state(), belt_confidence=self.belt.confidence,
            surface_moving_frac=round(self.belt.moving_frac, 2),
            objects=[dict(id=tr.id, x_mm=round(tr.x), speed_mm_s=round(tr.v, 1),
                          slipping=self._slipping(tr, belt_v)) for tr in on_belt],
            proc_fps=round(self._fps, 1),
        )
        return self.last, rect

    def _slipping(self, tr, belt_v):
        if tr.hits < 8:
            return False
        diff = abs(tr.v - belt_v)
        return diff > 40 and diff > 0.25 * max(abs(belt_v), 1)

    # ---- drawing ------------------------------------------------------------
    def draw(self, frame, rect=None, with_plane_view=True):
        out = frame.copy()
        s = self.cfg.mm_per_px
        st = self.last
        outline = self.plane.outline_image().astype(np.int32)
        cv2.polylines(out, [outline], True, CYAN, 1, cv2.LINE_AA)
        line = self.plane.mm_to_image([[self.plane.count_line_mm, 0], [self.plane.count_line_mm, self.cfg.belt_width_mm]])
        cv2.line(out, tuple(line[0].astype(int)), tuple(line[1].astype(int)), AMBER, 2, cv2.LINE_AA)
        cv2.putText(out, "COUNT LINE", tuple((line[0] + (-40, -8)).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, AMBER, 1, cv2.LINE_AA)

        belt_v = st.get("belt_speed_mm_s", 0.0)
        for tr in self.trk.tracks:
            if tr.det is None or tr.hits < 3:
                continue
            col = GREEN if tr.counted else WHITE
            slip = self._slipping(tr, belt_v)
            if slip:
                col = RED
            poly = self.plane.to_image(tr.det.contour).astype(np.int32)
            cv2.polylines(out, [poly], True, col, 2, cv2.LINE_AA)
            top = poly[np.argmin(poly[:, 1])]
            label = "#%d  %d mm/s%s" % (tr.id, round(tr.v), "  SLIP" if slip else "")
            # stagger labels so touching objects do not print on top of each other
            self._label(out, label, (int(top[0]) - 30, int(top[1]) - 8 - 20 * (tr.id % 2)), col)

        self._hud(out, st)
        if with_plane_view and rect is not None:
            out = np.vstack([out, self._plane_view(rect, out.shape[1])])
        return out

    def _plane_view(self, rect, width):
        s = self.cfg.mm_per_px
        view = rect.copy()
        m = self.det.mask
        tint = np.zeros_like(view)
        tint[m > 0] = (0, 160, 0)
        view = cv2.addWeighted(view, 1.0, tint, 0.35, 0)
        x = int(self.plane.count_line_mm / s)
        cv2.line(view, (x, 0), (x, view.shape[0]), AMBER, 2)
        for tr in self.trk.tracks:
            if tr.det is None or tr.hits < 3:
                continue
            d = tr.det
            cv2.rectangle(view, (int(d.x0), int(d.y0)), (int(d.x1), int(d.y1)), GREEN if tr.counted else WHITE, 1)
            cv2.putText(view, "#%d" % tr.id, (int(d.x0) + 3, int(d.y0) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
        h = int(view.shape[0] * width / view.shape[1])
        view = cv2.resize(view, (width, h), interpolation=cv2.INTER_AREA)
        bar = np.full((26, width, 3), 30, np.uint8)
        cv2.putText(bar, "Belt plane (top-down, %.0f mm per px)   green = segmented objects   flow ->" % s,
                    (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, WHITE, 1, cv2.LINE_AA)
        return np.vstack([bar, view])

    @staticmethod
    def _label(img, text, org, col):
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        x, y = max(0, org[0]), max(h + 4, org[1])
        cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + 4), (20, 20, 20), -1)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

    @staticmethod
    def _hud(img, st):
        x0, y0, w, h = 14, 44, 300, 132
        roi = img[y0:y0 + h, x0:x0 + w]
        img[y0:y0 + h, x0:x0 + w] = (roi * 0.35).astype(np.uint8)
        state = st.get("belt_state", "")
        scol = {"RUNNING": GREEN, "SLOWED": AMBER, "STOPPED": RED}.get(state, WHITE)
        f = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, "OBJECTS PASSED", (x0 + 12, y0 + 22), f, 0.48, WHITE, 1, cv2.LINE_AA)
        cv2.putText(img, str(st.get("count", 0)), (x0 + 190, y0 + 26), f, 0.9, GREEN, 2, cv2.LINE_AA)
        cv2.putText(img, "BELT SPEED", (x0 + 12, y0 + 56), f, 0.48, WHITE, 1, cv2.LINE_AA)
        cv2.putText(img, "%d mm/s" % round(st.get("belt_speed_mm_s", 0)), (x0 + 150, y0 + 58), f, 0.65, scol, 2, cv2.LINE_AA)
        cv2.putText(img, "BELT STATE", (x0 + 12, y0 + 86), f, 0.48, WHITE, 1, cv2.LINE_AA)
        cv2.putText(img, state, (x0 + 150, y0 + 88), f, 0.6, scol, 2, cv2.LINE_AA)
        n = len(st.get("objects", []))
        conf = st.get("belt_confidence", "")
        cv2.putText(img, "on belt: %d   speed src: %s   %d fps" % (n, conf, st.get("proc_fps", 0)),
                    (x0 + 12, y0 + 116), f, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
