"""Score a run against the test video's ground truth.

  python tools/evaluate.py --log out/sim --gt samples/conveyor_sim
"""
import argparse
import csv
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--gt", required=True, help="ground-truth prefix, e.g. samples/conveyor_sim")
    ap.add_argument("--skip", type=float, default=1.0, help="ignore the first N seconds (warm-up)")
    a = ap.parse_args()

    gt = list(csv.DictReader(open(a.gt + "_gt_frames.csv")))
    pr = list(csv.DictReader(open(a.log + "/frames.csv")))
    n = min(len(gt), len(pr))
    t = np.array([float(gt[i]["t"]) for i in range(n)])
    v_gt = np.array([float(gt[i]["belt_speed_mm_s"]) for i in range(n)])
    v_pr = np.array([float(pr[i]["belt_speed_mm_s"]) for i in range(n)])
    c_gt = np.array([int(gt[i]["count"]) for i in range(n)])
    c_pr = np.array([int(pr[i]["count"]) for i in range(n)])
    st = [pr[i]["belt_state"] for i in range(n)]
    keep = t >= a.skip
    err = np.abs(v_pr - v_gt)[keep]
    stopped = (v_gt == 0) & keep
    running = (v_gt > 50) & keep

    print("== belt speed ==")
    print("  mean abs error      %.1f mm/s" % err.mean())
    print("  median abs error    %.1f mm/s" % np.median(err))
    print("  95th pct abs error  %.1f mm/s" % np.percentile(err, 95))
    print("  mean %% error (belt > 50 mm/s)  %.1f %%" % (100 * np.mean(np.abs(v_pr - v_gt)[running] / v_gt[running])))
    print("  'STOPPED' while belt stopped: %.0f %% of frames" % (100 * np.mean([st[i] == "STOPPED" for i in np.where(stopped)[0]])))
    print("  'STOPPED' while belt moving > 50 mm/s: %d frames" % sum(st[i] == "STOPPED" for i in np.where(running)[0]))
    first_stop = next((t[i] for i in np.where(stopped)[0]), None)
    pred_stop = next((t[i] for i in range(n) if st[i] == "STOPPED" and t[i] >= (first_stop or 0) - 2), None)
    if first_stop is not None and pred_stop is not None:
        print("  stop detected %.2f s after the belt actually stopped" % (pred_stop - first_stop))

    print("== count ==")
    print("  ground truth %d   predicted %d" % (c_gt[-1], c_pr[-1]))
    lag = np.abs(c_pr - c_gt)
    print("  frames where running count differs from truth: %.1f %% (max diff %d)" % (100 * np.mean(lag > 0), lag.max()))

    gto = json.load(open(a.gt + "_gt_objects.json"))
    ev = list(csv.DictReader(open(a.log + "/counted.csv")))
    used = set()
    errs, rows = [], []
    for g in gto:
        best, bd = None, 1e9
        for j, e in enumerate(ev):
            d = abs(float(e["t"]) - g["t"])
            if j not in used and d < bd:
                best, bd = j, d
        if best is not None and bd <= 0.6:
            used.add(best)
            sp = float(ev[best]["speed_mm_s"])
            errs.append(abs(sp - g["speed"]))
            rows.append((g["t"], g["kind"], g["color"], g["speed"], sp, g["slip"]))
        else:
            rows.append((g["t"], g["kind"], g["color"], g["speed"], None, g["slip"]))
    missed = sum(r[4] is None for r in rows)
    extra = len(ev) - len(used)
    print("  matched %d / %d crossings, missed %d, extra %d" % (len(used), len(gto), missed, extra))
    print("== object speed at the count line ==")
    if errs:
        print("  mean abs error %.1f mm/s, max %.1f mm/s" % (np.mean(errs), np.max(errs)))
    for r in rows:
        if r[5] != 1.0 or r[4] is None:
            print("  t=%6.2f %-4s %-9s true %6.1f  measured %s  (slip x%.1f)" % (r[0], r[1], r[2], r[3], r[4], r[5]))


if __name__ == "__main__":
    main()
