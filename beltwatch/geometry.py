"""Camera-to-belt geometry: config loading and perspective rectification.

The camera sees the belt at an angle, so pixel distances mean different
millimetres in different parts of the image. Four clicked belt corners plus
the real belt length and width give a homography that maps the camera view
to a flat, top-down "belt plane" where 1 px is a fixed number of mm and the
belt always runs left to right. Every measurement happens in that plane.
"""
import json
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np


@dataclass
class Config:
    # belt corners in the camera image: upstream-far, downstream-far,
    # downstream-near, upstream-near (i.e. TL, TR, BR, BL once rectified)
    corners: list
    belt_length_mm: float            # real length between upstream and downstream corners
    belt_width_mm: float             # real belt width
    count_line_mm: float = None      # where objects are counted (default: 60% along)
    mm_per_px: float = 2.0           # resolution of the rectified belt plane
    min_object_mm: float = 70.0      # smallest object worth counting (along flow)
    stop_speed_mm_s: float = 12.0    # below this the belt is reported as stopped
    detect_thresh: float = 16.0      # min colour/brightness difference from the belt
    edge_margin_mm: float = 25.0     # ignore this much at the belt's side edges
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            d = json.load(fh)
        return cls(**d)

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(asdict(self), fh, indent=2)


class BeltPlane:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mm_per_px = cfg.mm_per_px
        self.w = int(round(cfg.belt_length_mm / cfg.mm_per_px))
        self.h = int(round(cfg.belt_width_mm / cfg.mm_per_px))
        src = np.float32(cfg.corners)
        dst = np.float32([[0, 0], [self.w, 0], [self.w, self.h], [0, self.h]])
        self.H = cv2.getPerspectiveTransform(src, dst)
        self.Hinv = np.linalg.inv(self.H)
        line_mm = cfg.count_line_mm if cfg.count_line_mm is not None else 0.6 * cfg.belt_length_mm
        self.count_line_mm = line_mm

    def rectify(self, frame):
        return cv2.warpPerspective(frame, self.H, (self.w, self.h), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)

    def to_image(self, pts_plane_px):
        """Belt-plane pixel points (N,2) -> camera image points (N,2)."""
        p = np.asarray(pts_plane_px, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.Hinv).reshape(-1, 2)

    def mm_to_image(self, pts_mm):
        return self.to_image(np.asarray(pts_mm, np.float32) / self.mm_per_px)

    def outline_image(self):
        return np.float32(self.cfg.corners)
