# beltwatch

Live conveyor monitoring from an ordinary CCTV camera. From one off-angle video feed it reports three numbers, every frame:

1. **Objects passed**: a running count at a virtual line across the belt
2. **Speed of each object** in mm/s
3. **Speed of the belt itself** in mm/s, plus a state: RUNNING / SLOWED / STOPPED

It is plain OpenCV + NumPy (no GPU, no training data) and runs at about **30 fps on a single CPU core**, so it fits an edge box next to the camera.

![demo frame](samples/demo_frame.jpg)

*Top: camera view with each object's id and speed, the count line and the live numbers. Bottom: the same frame flattened to a top-down "belt plane" with the segmentation shown in green.*

---

## How it works

```
camera frame ──► rectify to belt plane ──► segment objects ──► split touching objects ──► track + count
                        │                                                                   │
                        └──────────► belt-surface optical flow ◄── object speeds (cross-check)
```

**1. Rectify (`geometry.py`).** The camera looks at the belt at an angle, so a pixel near the camera covers fewer millimetres than one far away. Four clicked belt corners plus the real belt length and width give a homography that maps the view to a flat, top-down plane where 1 px = 2 mm and the belt always runs left to right. Every measurement happens there, so speeds come out in real mm/s.

**2. Find objects on a moving belt (`detector.py`).** Ordinary background subtraction fails because the belt itself moves. Instead the belt's colour is modelled per row of the belt plane (a row runs along the flow, so it is mostly bare belt). It is learned only from pixels that were bare belt in the previous frame, so a lane packed with boxes cannot turn "box" into "belt". A pixel is an object when it differs from its row's belt colour. Brightness is compared as a ratio, so dimmer light keeps the same contrast, and it gets less weight than colour, so soft shadows are mostly ignored.

**3. Split touching objects (`detector.py`).** Items that touch come out as one blob. A blob is cut where its width pinches (round items touching), or where a straight edge runs across it from one side to the other (the joint between two flush boxes). Both halves must be at least one minimum object long. That stops a printed label or a can's rim from becoming two objects.

**4. Track, count, measure (`tracker.py`).** Tracks live in millimetres. Each frame they are predicted forward by their own measured speed and matched to detections with the Hungarian algorithm. When the belt stops, the prediction is "stays put", so a stopped object is neither lost nor counted twice. A track is counted once, the first time its centre crosses the count line, and only after it has been seen for a few frames. A track lost for a frame or two is picked up again and keeps its id and "counted" flag. Object speed is a least-squares slope over the last 0.6 s.

**5. Belt speed (`belt_speed.py`).** Object speed is not belt speed: items can slip, roll or be held by a guide. So the belt is measured from its own surface (scuffs, seams, dirt). Feature points on the bare belt are tracked between frames with pyramidal Lucas-Kanade optical flow, with objects masked out. The estimate is the peak of their motion distribution.

---

## What happens on a real line, and how it is handled

| Real-world problem | What breaks | What beltwatch does |
|---|---|---|
| Camera at an angle | px/frame means different mm/s in different places | Homography to a metric top-down belt plane |
| Objects touching | Two items read as one blob, so the count is low | Split on width pinch or a side-to-side seam; minimum piece size guards against over-splitting |
| Uneven spacing / crowding | Per-row belt colour taken over by objects | Belt model learned only from last frame's bare-belt pixels |
| Belt slows or stops | Trackers that assume motion lose objects, then double count | Prediction uses each track's measured speed; count is once per track id |
| Object slipping on the belt | Belt speed taken from objects is wrong | Belt speed comes from the belt surface; slipping objects are flagged **SLIP** in red |
| Changing light, flicker | Thresholds drift, false objects, brightness change read as motion | Belt colour re-learned every frame; brightness compared as a ratio; frames brightness-normalised before optical flow |
| Low-bitrate CCTV compression | The codec "freezes" low-detail belt texture, so optical flow reads too low or zero | Use the moving cluster's peak, not a plain median; compare with an older frame when the belt is slow; when too few surface points move, cross-check with the objects (they cannot move together on a stopped belt) |
| Lens dirt, glare | Static points pull the belt speed to 0 | Same moving-cluster logic: static points are a minority on a running belt |
| One-frame mask glitches | A fragment becomes a new track and is counted twice | Fragments inside a matched object are ignored; lost tracks are re-identified |

---

## Results

There is no physical conveyor here, so I built a test video generator (`tools/make_test_video.py`). It renders a belt in an off-angle CCTV view and records the exact truth for every frame. Each clip is 64 s at 25 fps, 960×540, H.264 at CCTV-like quality, and contains:

- a belt that runs, slows, coasts to a stop for 4 s, restarts and speeds up
- uneven spacing, flush-touching boxes (same and different colours), boxes touching side by side, and round items touching
- one item that slips (moves at 60% of belt speed)
- slow light drift, flicker and a 7-second dimming to 62% brightness
- printed labels on some boxes, noise, blur, vignetting and compression artefacts

| Clip | Objects (true / counted) | Missed | Extra | Belt speed error (belt moving) | Object speed error | Stop detected after |
|---|---|---|---|---|---|---|
| seed 7 (development) | 32 / 32 | 0 | 0 | 2.8 % | 4.6 mm/s | 0.32 s |
| seed 21 | 31 / 31 | 0 | 0 | 3.0 % | 4.6 mm/s | 0.32 s |
| seed 99 | 33 / 33 | 0 | 0 | 3.1 % | 5.0 mm/s | 0.44 s |
| seed 314 (blind: never looked at during development) | 33 / 33 | 0 | 0 | 2.9 % | 4.5 mm/s | 0.32 s |

Being honest about the process: seeds 21 and 99 each exposed a bug when first run. Seed 21 missed one pair of small touching cans. On seed 99 a crowded lane produced one false object. Both were fixed (see the table above), and seed 314 was rendered only after that, as a clean final check.

Speed: about 30 fps on one core of the test machine (33 ms per frame for rectify, segment, split, flow and track; drawing excluded).

## Run it

```bash
pip install -r requirements.txt

# 1. regenerate the test clip (or use your own video / camera)
python tools/make_test_video.py --out samples/conveyor_sim.mp4

# 2. run: prints live JSON once a second, writes CSV logs and an annotated video
python -m beltwatch.run --source samples/conveyor_sim.mp4 --config configs/conveyor_sim.json \
    --log out/sim --out out/demo.mp4

# 3. score against the ground truth
python tools/evaluate.py --log out/sim --gt samples/conveyor_sim
```

### On a real camera

```bash
# one-time: click the 4 belt corners on the first frame, type the belt length and width in mm
python tools/calibrate.py --source 0 --out configs/my_line.json

# live, with a preview window (source can also be an RTSP URL)
python -m beltwatch.run --source 0 --config configs/my_line.json --show --log out/live
```

`--source` takes a webcam index, an RTSP/HTTP stream or a video file. The live JSON lines can be piped to a dashboard, an MQTT bridge or a PLC gateway:

```json
{"t": 44.0, "count": 16, "belt_speed_mm_s": 245.1, "belt_state": "RUNNING",
 "objects": [{"id": 16, "x_mm": 1452, "speed_mm_s": 246.0, "slipping": false}, ...]}
```

## Files

```
beltwatch/geometry.py     config + homography to the belt plane
beltwatch/detector.py     belt-colour model, segmentation, splitting touching objects
beltwatch/belt_speed.py   belt speed from surface optical flow, with object cross-check
beltwatch/tracker.py      tracking, line counting, per-object speed
beltwatch/pipeline.py     ties it together + the overlay
beltwatch/run.py          command line: camera / stream / file in; JSON, CSV, video out
tools/calibrate.py        click-the-corners calibration for a new camera
tools/make_test_video.py  CCTV-style test clip with exact ground truth
tools/evaluate.py         scores a run against the ground truth
```

## Limits and next steps

- **Belt similar in colour to the objects.** Segmentation is by colour and brightness difference. For grey-on-grey items I would add a small detector (e.g. YOLOv8n exported to ONNX/TensorRT, about 5 ms on a Jetson) feeding the same tracker.
- **Tall objects.** The homography is for the belt surface, so the top of a tall box appears shifted. Speed is unaffected (the shift is constant), but the count line should sit where the camera looks most straight down.
- **Very clean belts.** With no surface texture at all, belt speed falls back to the objects. A strip of tape or a painted mark on the belt fixes that permanently.
- **Belt running backwards.** It is measured (negative speed), but the count does not decrement.
- **Before deploying:** test on recorded footage from the actual line, and tune `min_object_mm` and `detect_thresh` in the config.
