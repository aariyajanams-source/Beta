# Beta

A bouldering session tracker with an experimental route finder: upload a photo of a wall, name a hold colour, and Beta
finds the holds of that colour, orders them bottom to top, measures the route's geometry, and gives a rough grade hint.

It is one small Python package: a FastAPI + SQLite tracker (accounts, gyms, problem sets, sessions, stats, leaderboard), a
classical computer-vision hold detector (OpenCV, no learned model), a grade estimator, a single-page web UI and a CLI.

![The web UI after logging a session and analysing a synthetic wall photo](docs/ui.jpg)

**Read this first:** the hold detector has only been tested on *synthetic, drawn* walls. It has never seen a real gym
photo. The grade estimate is a hand-set prior that has never been compared with real grades, and says so in every
response. The tracker half is ordinary CRUD that is fully tested. See [Limitations](#limitations).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.11+
pip install -e ".[dev]"
beta serve --db beta.db                                # http://127.0.0.1:8000
```

Open the page, pick a name and press Register. You get an API key that is shown once and stored only as a SHA-256 hash; the page
keeps it in your browser's `localStorage`. To see the API end to end without clicking, run
`python examples/walkthrough.py http://127.0.0.1:8000` against a running server (output in `docs/demo-output.txt`).
Interactive API docs are at `/docs`.

## What is in it

**Tracker.** Register, create a gym (its creator owns it), the owner sets problems (name, V grade, colour, wall), anyone logs
sessions and attempts against gym problems or free-entry grades. Stats per climber: sends, flash rate, grade pyramid,
send rate and attempts by grade, weekly volume. Leaderboard per gym with optional date window: 100 points per grade step
(V0 = 100), +20% for a flash, and each gym problem counts once (your best send). Grades are V0 to V17.

**Route finder.** `POST /api/analyze` (or `beta detect photo.jpg --colour red --overlay out.png`):

1. Resize to at most 1280 px, estimate the wall's lighting cast from near-white wall pixels and neutralise it (gray-world on
   those pixels, gains clipped to 0.7 to 1.45).
2. Threshold the chosen colour in HSV with a circular hue window (per-colour width) and minimum saturation/value.
3. Clean up with morphology, take connected components, drop blobs outside a plausible size range or too ragged
   (solidity), and split peanut-shaped merged blobs (two touching holds) with a distance-transform watershed.
4. Sort bottom to top and compute route features in metres: number of holds, longest and mean reach, height span, sideways
   spread, mean and smallest hold size. **The pixel-to-metre scale comes from the `wall_height_m` you type (default 4.5),
   not from the photo.**
5. Grade hint from an estimator (below). With fewer than 3 holds it returns no features and says why.

`beta colours photo.jpg` lists which colours look like routes in a photo. Supported colours: red, orange, yellow, green,
blue, purple, pink, or a `#rrggbb` hex. White, black and grey routes are not supported (they cannot be separated from the
wall by hue); asking for one returns an error rather than a guess.

![A synthetic wall and the red route Beta found on it](docs/sample-wall.jpg)

**Grade estimators.** `PriorEstimator` is the default: hand-set weights on reach, hold size, sideways spread and move count,
returning a deliberately wide band (plus or minus three grades) with `validated: false`. `LinearEstimator` is ridge
regression you fit on routes *you* know the grades of:

```bash
beta features photo1.jpg --colour red --grade V3 --header > routes.csv   # one row per route
beta features photo2.jpg --colour blue --grade V5 >> routes.csv
beta train routes.csv --out model.json       # refuses fewer than 30 routes; prints leave-one-out error vs. a guess-the-average baseline
beta serve --db beta.db --model model.json
```

A trained model is only marked validated if its leave-one-out error beats the average-grade baseline, and below 60 routes
it is reported as a noisy estimate. The 30-route floor exists because a trial fit on arbitrary random labels "beat" the
baseline on 30 samples by chance (1.23 vs 1.55 mean error).

## Measured results

`beta bench --n 40 --seed 7` generates drawn walls (1000x1400 px: bolt-hole grid, grey volumes, lighting gradients, colour
casts, noise, blur, JPEG, hold colours that sit near the target hue) and compares detections with known hold positions.
A detection counts if it lies within `max(8, 0.8 x radius)` pixels of an unmatched true hold. 40 images per tier, 10% of
them with no hold of the target colour. Full output in `docs/bench-output.txt`.

| tier | precision | recall | F1 | mean position error | empty-colour images with a false hold |
|---|---|---|---|---|---|
| easy | 1.000 | 1.000 | 1.000 | 1.4 px | 0 of 4 |
| medium | 1.000 | 1.000 | 1.000 | 1.3 px | 0 of 4 |
| hard | 0.968 | 0.896 | 0.930 | 2.8 px | 1 of 4 |

Ablation on the same images (`--no-white-balance`): hard tier precision 0.931, recall 0.817, F1 0.870. Easy and medium are
unchanged, so the white balance step matters only when the lighting cast is strong.

How much to trust these numbers:

- **They are scores on images I drew.** The generator was written by the same person as the detector and the hold shapes are
  simple ellipses. Perfect easy/medium scores say the benchmark is not hard there, not that real walls are solved. Real
  photographs add things the generator does not have: glare, shadows from people, chalk, holds of the same colour on other
  routes, motion blur, wide-angle distortion, perspective.
- **Some detector choices were made after looking at benchmark failures.** The white-balance step, per-colour hue
  windows and the touching-hold splitter were developed while looking at misses on seed 0. The table above is seed 7,
  which was not used while developing. The first version of the benchmark scored 1.000 on easy and medium, which was
  too easy, so I made the generator harder (faded holds, colour casts); I did not tune the detector to the generator beyond
  what the seed-0 diagnosis showed.
- In an earlier diagnosis (before the later detector changes, on a different seed) the hard-tier misses were mostly holds
  whose hue drifted outside the colour window under a strong cast, and touching holds. I have not re-diagnosed the
  remaining misses on seed 7.
- Position error is in pixels of the synthetic image. It says nothing about the metric reach distances, which depend on
  your `wall_height_m`.

## Limitations

- **Not tested on real photos.** Nothing here has been evaluated on a gym photo. Expect failures on glare, mixed lighting,
  heavily angled shots and walls where several routes share a hue.
- **Grade estimate is a placeholder.** Geometry is a weak signal for grade (it ignores hold type, wall angle, movement,
  setter intent). The prior has never been compared with real grades. The trainer exists so you can measure that yourself,
  and the 30-route minimum plus the baseline comparison are there so it cannot flatter itself.
- **Scale is an input.** Reach lengths in metres rely on the wall height you provide and a flat, front-on photo.
- **Colour routes only.** No white, black or grey routes; hex colours use a generic hue window and are the least reliable.
- **Single-instance tracker.** SQLite with one connection per request, open registration, no rate limiting, no password
  reset (a lost API key means a new account), no email. Fine for a gym group on a private network; not hardened for the public
  internet. Put it behind a reverse proxy with TLS if you expose it.
- **V scale only.** Font grades and other systems are not converted.
- **Uploads:** PNG and JPEG only, 8 MB and 25 megapixels maximum, enforced by reading the header before decoding.
- The 83 tests pass from a clean wheel install on Python 3.11, 3.12 and 3.13 (run locally on Linux; not tried on Windows or macOS). CI runs the same matrix.

## Development

```bash
ruff check . && ruff format --check .
pytest                      # 83 tests, about 30 s (one starts a real server and hammers it from threads)
beta bench --n 40 --seed 7  # regenerate docs/bench-output.txt
beta synth --out samples --n 3 --tier hard   # write sample walls to try the detector on
```

Layout: `src/beta/api.py` (HTTP), `db.py`, `stats.py`, `grades.py`, `grade_model.py`, `imageio.py` (safe image decoding),
`vision/` (colours, holds, features, synthetic walls, benchmark), `static/index.html` (UI), `cli.py`. Design decisions and
their reasons are in [docs/DESIGN.md](docs/DESIGN.md); notes for coding agents in [AGENTS.md](AGENTS.md).

MIT licensed.
