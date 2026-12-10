"""Render a CCTV-style conveyor video with exact ground truth.

The scene is drawn top-down in belt coordinates (mm), then warped into an
off-angle camera view with noise, blur, vignetting, lighting changes and
video compression. Every object position and the belt speed are known, so
the pipeline's output can be scored against them.

What the clip contains:
  * belt that runs, slows, stops for ~4 s, restarts and speeds up
  * uneven spacing, flush-touching boxes (same and different colours),
    two boxes touching side by side, round items touching
  * one item that slips (moves at 60% of belt speed)
  * slow light drift, a sudden dimming, small flicker
  * a printed label on some boxes (should not be split as two objects)

Usage:
  python tools/make_test_video.py --out samples/conveyor_sim.mp4
"""
import argparse
import csv
import json
import math
import os
import subprocess

import cv2
import numpy as np

# ---- scene geometry -------------------------------------------------------
BELT_LEN = 2400.0        # visible belt length along flow (mm)
BELT_W = 600.0           # belt width (mm)
S = 0.5                  # render scale, px per mm (top-down canvas)
CW, CH = int(BELT_LEN * S), int(BELT_W * S)
LOOP = 7000.0            # belt loop length (mm), texture repeats after this
FRAME_W, FRAME_H = 960, 540
FPS = 25
DURATION = 64.0
COUNT_LINE = 1440.0      # mm from the belt's upstream edge

# Belt corners in the camera image (off-angle view): TL, TR, BR, BL,
# where "left" is upstream and "top" is the far edge of the belt.
CAM_PTS = np.float32([[150, 236], [858, 158], [934, 318], [52, 428]])


def belt_speed(t):
    """Ground-truth belt speed in mm/s."""
    if t < 12:
        return 320.0
    if t < 17:
        return 320.0 - (t - 12) / 5 * 180.0          # slow to 140
    if t < 24:
        return 140.0
    if t < 26:
        return 140.0 - (t - 24) / 2 * 140.0          # coast to a stop
    if t < 30:
        return 0.0                                   # stopped
    if t < 33:
        return (t - 30) / 3 * 260.0                  # restart
    if t < 50:
        return 260.0 + 15.0 * math.sin(2 * math.pi * (t - 33) / 6.0)
    if t < 53:
        return 260.0 + (t - 50) / 3 * 140.0
    return 400.0


def light_gain(t, rng_flicker):
    g = 1.0 + 0.12 * math.sin(2 * math.pi * t / 11.0)
    if 40.0 <= t < 47.0:                             # lights dimmed
        g *= 0.62
    g *= 1.0 + rng_flicker.uniform(-0.025, 0.025)    # flicker
    return g


def make_belt_texture(rng):
    n = int(LOOP * S)
    base = np.full((CH, n), 96.0, np.float32)
    speckle = rng.normal(0, 18, (CH, n)).astype(np.float32)
    speckle = cv2.GaussianBlur(speckle, (0, 0), 1.5)
    base += speckle
    # wear: dirt spots and worn patches (what a used belt really looks like)
    for _ in range(900):
        y, x0 = int(rng.integers(0, CH)), int(rng.integers(0, n))
        r = int(rng.integers(1, 4))
        cv2.circle(base, (x0, y), r, float(96 + rng.choice([-1, 1]) * rng.integers(18, 34)), -1, cv2.LINE_AA)
    # long scuffs along the flow
    for _ in range(160):
        y = rng.integers(0, CH)
        x0 = rng.integers(0, n)
        ln = rng.integers(20, 160)
        cv2.line(base, (int(x0), int(y)), (int(x0 + ln), int(y + rng.integers(-3, 4))),
                 float(96 + rng.integers(-30, 30)), 1)
    # splice / cleat lines across the belt, uneven spacing
    x = 0.0
    while x < LOOP:
        x += rng.uniform(250, 600)
        px = int(x * S) % n
        base[:, px:px + 2] -= 22
    base = np.clip(base, 0, 255)
    tex = np.dstack([base * 0.98, base, base * 1.03])   # slightly cool grey
    return np.clip(tex, 0, 255).astype(np.uint8)


def make_objects(rng):
    """Objects are spawned at belt positions (mm of belt travel)."""
    palette = {
        "cardboard": (70, 130, 185), "white": (225, 228, 230),
        "blue": (170, 90, 40), "red": (50, 55, 190), "green": (70, 150, 70),
        "dark": (52, 50, 48), "yellow": (40, 190, 215),
    }
    names = list(palette)
    objs = []
    p = 150.0
    oid = 0

    def add(kind, color, lx, wy, y, slip=1.0, label=False, spawn=None, rot=0.0):
        nonlocal oid
        objs.append(dict(id=oid, kind=kind, color=palette[color], cname=color,
                         lx=lx, wy=wy, y=y, slip=slip, label=label,
                         spawn=p if spawn is None else spawn, rot=rot))
        oid += 1

    script = []  # build a varied sequence of situations
    for i in range(40):
        script.append(rng.choice(["single", "single", "single", "pair_flush",
                                  "pair_same", "cans_touch", "side_by_side"],
                                 p=[.3, .2, .15, .1, .1, .08, .07]))
    script[3] = "pair_same"
    script[6] = "slip"
    script[9] = "side_by_side"

    for kind in script:
        if kind == "single":
            lx, wy = rng.uniform(120, 260), rng.uniform(110, 300)
            y = rng.uniform(40 + wy / 2, BELT_W - 40 - wy / 2)
            add("box", rng.choice(names), lx, wy, y, label=rng.random() < 0.4,
                rot=rng.uniform(-4, 4))
            p += lx + rng.uniform(60, 650)
        elif kind == "pair_flush":
            c1, c2 = rng.choice(names, 2, replace=False)
            l1, l2 = rng.uniform(130, 220), rng.uniform(130, 220)
            wy = rng.uniform(150, 260)
            y = rng.uniform(60 + wy / 2, BELT_W - 60 - wy / 2)
            add("box", c1, l1, wy, y)
            p += l1                       # second box starts exactly behind
            add("box", c2, l2, wy, y)
            p += l2 + rng.uniform(150, 600)
        elif kind == "pair_same":
            c = rng.choice(["cardboard", "white"])
            l = rng.uniform(140, 200)
            wy = rng.uniform(160, 240)
            y = BELT_W / 2
            add("box", c, l, wy, y)
            p += l
            add("box", c, l, wy, y)
            p += l + rng.uniform(200, 600)
        elif kind == "cans_touch":
            d = rng.uniform(95, 135)
            y = rng.uniform(80 + d / 2, BELT_W - 80 - d / 2)
            c = rng.choice(names)
            add("can", c, d, d, y)
            p += d
            add("can", c, d, d, y)
            p += d + rng.uniform(150, 600)
        elif kind == "side_by_side":
            c1, c2 = rng.choice(names, 2, replace=False)
            l = rng.uniform(150, 220)
            w1, w2 = rng.uniform(150, 220), rng.uniform(150, 220)
            y1 = BELT_W / 2 - w1 / 2
            y2 = BELT_W / 2 + w2 / 2
            add("box", c1, l, w1, y1, spawn=p)
            add("box", c2, l, w2, y2, spawn=p)
            p += l + rng.uniform(200, 600)
        elif kind == "slip":
            # a round item that rolls back against the belt: 60% speed.
            # Give it room so nothing behind catches up inside the view.
            d = 120
            add("can", "yellow", d, d, BELT_W * 0.3, slip=0.6)
            p += d + 1500
    return objs


def obj_x(o, belt_pos):
    """Leading-edge-relative centre x (mm) of object o at belt travel belt_pos."""
    travelled = (belt_pos - o["spawn"]) * o["slip"]
    return travelled - o["lx"] / 2


def draw_objects(canvas, objs, belt_pos):
    for o in objs:
        cx = obj_x(o, belt_pos)
        if cx < -o["lx"] or cx > BELT_LEN + o["lx"]:
            continue
        cy = o["y"]
        col = tuple(int(c) for c in o["color"])
        shade = tuple(int(c * 0.55) for c in col)
        # soft contact shadow, offset away from the light
        sh = canvas.copy()
        if o["kind"] == "box":
            rect = ((cx * S + 5, cy * S + 5), (o["lx"] * S, o["wy"] * S), o["rot"])
            cv2.fillPoly(sh, [cv2.boxPoints(rect).astype(np.int32)], (0, 0, 0), cv2.LINE_AA)
        else:
            cv2.circle(sh, (int(cx * S + 5), int(cy * S + 5)), int(o["lx"] * S / 2), (0, 0, 0), -1, cv2.LINE_AA)
        cv2.addWeighted(sh, 0.18, canvas, 0.82, 0, canvas)
        if o["kind"] == "box":
            rect = ((cx * S, cy * S), (o["lx"] * S, o["wy"] * S), o["rot"])
            pts = cv2.boxPoints(rect).astype(np.int32)
            cv2.fillPoly(canvas, [pts], col, cv2.LINE_AA)
            cv2.polylines(canvas, [pts], True, shade, 2, cv2.LINE_AA)
            if o["label"]:
                lw, lh = o["lx"] * 0.4, o["wy"] * 0.3
                lrect = ((cx * S, cy * S), (lw * S, lh * S), o["rot"])
                cv2.fillPoly(canvas, [cv2.boxPoints(lrect).astype(np.int32)], (235, 235, 235), cv2.LINE_AA)
                cv2.line(canvas, (int((cx - lw / 3) * S), int(cy * S)),
                         (int((cx + lw / 3) * S), int(cy * S)), (40, 40, 40), 1)
        else:
            r = int(o["lx"] * S / 2)
            cv2.circle(canvas, (int(cx * S), int(cy * S)), r, col, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(cx * S), int(cy * S)), r, shade, 2, cv2.LINE_AA)
            cv2.circle(canvas, (int(cx * S), int(cy * S)), int(r * 0.55), shade, 1, cv2.LINE_AA)


def make_background(rng):
    bg = np.full((FRAME_H, FRAME_W, 3), 58, np.float32)
    bg += cv2.GaussianBlur(rng.normal(0, 18, (FRAME_H, FRAME_W)).astype(np.float32), (0, 0), 3)[..., None]
    bg = np.clip(bg, 0, 255).astype(np.uint8)
    # floor markings and the belt frame (side rails)
    cv2.line(bg, (0, 500), (960, 380), (40, 160, 190), 6)
    rails_out = np.float32([[150, 236], [858, 158], [934, 318], [52, 428]])
    off = np.float32([[-4, -14], [-2, -12], [4, 14], [-2, 16]])
    cv2.fillPoly(bg, [(rails_out + off).astype(np.int32)], (85, 88, 92))
    cv2.fillPoly(bg, [(rails_out + off * 0.4).astype(np.int32)], (120, 125, 130))
    return bg


def vignette():
    yy, xx = np.mgrid[0:FRAME_H, 0:FRAME_W].astype(np.float32)
    d = np.sqrt(((xx - FRAME_W * 0.55) / FRAME_W) ** 2 + ((yy - FRAME_H * 0.45) / FRAME_H) ** 2)
    return (1.0 - 0.55 * d ** 2)[..., None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="samples/conveyor_sim.mp4")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    flick = np.random.default_rng(args.seed + 1)

    tex = make_belt_texture(rng)
    objs = make_objects(rng)
    bg = make_background(rng)
    vig = vignette()
    dst = np.float32([[0, 0], [CW, 0], [CW, CH], [0, CH]])
    Hm = cv2.getPerspectiveTransform(dst, CAM_PTS)
    belt_mask = cv2.warpPerspective(np.full((CH, CW), 255, np.uint8), Hm, (FRAME_W, FRAME_H))
    belt_mask_f = (cv2.GaussianBlur(belt_mask, (3, 3), 0).astype(np.float32) / 255)[..., None]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    raw = args.out + ".raw.avi"
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (FRAME_W, FRAME_H))

    gt_rows = []
    crossings = {}
    n_frames = int(DURATION * FPS)
    belt_pos = 0.0
    prev_x = {}
    ntex = tex.shape[1]
    cols = np.arange(CW)
    for f in range(n_frames):
        t = f / FPS
        v = belt_speed(t)
        if f > 0:
            belt_pos += v / FPS
        # belt texture moves with the belt
        idx = ((cols - int(round(belt_pos * S))) % ntex)
        canvas = tex[:, idx].copy()
        draw_objects(canvas, objs, belt_pos)
        cam = cv2.warpPerspective(canvas, Hm, (FRAME_W, FRAME_H), flags=cv2.INTER_LINEAR)
        frame = bg.astype(np.float32) * (1 - belt_mask_f) + cam.astype(np.float32) * belt_mask_f
        frame *= vig * light_gain(t, flick)
        frame = cv2.GaussianBlur(frame, (3, 3), 0.8)
        frame += flick.normal(0, 4.0, frame.shape).astype(np.float32)
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        # CCTV burn-in
        cv2.putText(frame, "CAM-03  LINE B", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        stamp = "2026-12-10 14:%02d:%02d" % (int(t) // 60 + 22, int(t) % 60)
        cv2.putText(frame, stamp, (FRAME_W - 230, FRAME_H - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        vw.write(frame)

        # ground truth
        for o in objs:
            x = obj_x(o, belt_pos)
            px = prev_x.get(o["id"], -1e9)
            if px < COUNT_LINE <= x and o["id"] not in crossings:
                crossings[o["id"]] = dict(id=o["id"], t=round(t, 3), speed=round(v * o["slip"], 1),
                                          kind=o["kind"], color=o["cname"], slip=o["slip"])
            prev_x[o["id"]] = x
        gt_rows.append((f, round(t, 3), round(v, 2), len(crossings)))
    vw.release()

    # H.264 at CCTV-ish quality (adds real compression artefacts)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "28", "-pix_fmt", "yuv420p", args.out], check=True)
    os.remove(raw)

    base = os.path.splitext(args.out)[0]
    with open(base + "_gt_frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t", "belt_speed_mm_s", "count"])
        w.writerows(gt_rows)
    with open(base + "_gt_objects.json", "w") as fh:
        json.dump(sorted(crossings.values(), key=lambda r: r["t"]), fh, indent=1)
    print("frames", n_frames, "objects crossing line", len(crossings))


if __name__ == "__main__":
    main()
