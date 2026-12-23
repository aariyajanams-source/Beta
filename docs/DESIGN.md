# Design notes

Decisions that are not obvious from the code, and the reasons for them.

## Classical CV instead of a detector network

The route finder uses colour thresholding, morphology and a watershed, not a trained object detector. Reasons: there is no
labelled set of gym photos available to me, a network trained on drawn images would learn the drawing style, and a
hue-based method fails in ways you can see and fix (the overlay shows what it kept). The cost is that it handles only
coloured routes and is sensitive to lighting, which is why white balance exists. If real labelled photos ever exist, the
`vision/bench.py` harness and `detect_holds` signature are the seam to swap a learned detector behind.

## Hue window, not RGB distance

Holds are matched on a circular hue distance with per-colour tolerance, plus minimum saturation and value, because hue is
the most lighting-stable of the three HSV channels. Windows are per colour (green is wide, red and pink are narrow) because
the perceptual spread differs; a single global window lost pure blue (a 215 degree centre missed 230 degree holds). Hex colours get one default
width and are the least reliable path.

## White balance from the wall, not the holds

Gym walls are mostly white or pale. Pixels that are bright and low-saturation are assumed to be wall; the least-saturated half
of them is taken as neutral and per-channel gains are derived from it, clipped to 0.7 to 1.45 so a wrong guess cannot invert
colours. It needs at least 20% of the image to qualify, otherwise it does nothing. This was added after a benchmark
ablation showed hard-tier recall improving from 0.769 to 0.894 on one seed (later runs: see README). It fails on dark or
coloured walls, in which case it silently does nothing rather than guess.

## Splitting touching holds

Two holds of one colour that touch merge into one blob with roughly twice the area and a waist. A blob is considered merged
if it is at least 1.3x the median blob area and its solidity is at most 0.93; it is then split with a distance-transform
watershed seeded from the cores. The first implementation did nothing (the background marker was mislabelled), caught
because a test with a known touching pair did not change the count; it was fixed and the test kept.

## Route features and the scale assumption

Features are in metres so a model fitted at one gym is not meaningless at another, but the photo has no scale. The user supplies
the visible wall height; everything metric is relative to that number and the API response repeats it in `scale_assumption`.
Perspective and wall angle are not corrected.

## Two estimators, one honest interface

The estimator returns grade, a band, a `basis` string and `validated`. The hand-set prior is always `validated: false`. The
ridge model reports leave-one-out error next to the error of always guessing the mean grade, refuses to train under 30 routes,
and only claims `beats_baseline` when it does. Without that, a model trained on noise looked good on 30 samples (see the README),
so the interface makes it hard to publish an unmeasured grade by accident.

## Tracker

- One SQLite connection per request, WAL mode, foreign keys on. FastAPI may create, use and close that connection on different
  worker threads, so it is opened with `check_same_thread=False`. This was a real bug: it passed the test client and crashed
  against a real server, which is why `test_real_server_handles_many_concurrent_requests` starts uvicorn.
- API keys are random, shown once, stored as SHA-256. They are high-entropy so a plain hash (no salt/KDF) is adequate; a
  password scheme would need a slow KDF.
- Permissions: only a gym's creator can add or change its problems; users can read and change only their own sessions and logs.
- Leaderboard counts each gym problem once per climber (best send), so repeating an easy problem cannot farm points. Free-entry
  grades count for personal stats but not for the leaderboard.
- Uploads are decoded only after a header peek against byte and pixel limits (decompression-bomb guard); only PNG and JPEG are
  accepted.
- The UI renders server data with `textContent` only, never `innerHTML`.

## Not done, on purpose

Real-photo evaluation, perspective correction, white/black/grey routes, rate limiting, password reset, grade systems other than V,
and a mobile app. All are listed in the README limitations rather than half-built.
