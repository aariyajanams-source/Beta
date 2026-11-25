# Beta
> Point your phone at a bouldering wall. Beta finds the holds, groups them into routes, estimates each route's grade, and logs your sends.

*"Beta" is climbing slang for information about how to climb a route.*

![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2-red)
![FastAPI](https://img.shields.io/badge/FastAPI-0.11x-teal)
![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Contents

1. [Why I built this](#why-i-built-this)
2. [What it does](#what-it-does)
3. [What already exists](#what-already-exists)
4. [Pipeline](#pipeline)
5. [Grade model](#grade-model)
6. [Tracker](#tracker)
7. [Evaluation](#evaluation)
8. [Data](#data)
9. [Privacy](#privacy)
10. [Run it](#run-it)
11. [API](#api)
12. [Design decisions](#design-decisions)
13. [Limits](#limits)
14. [Project structure](#project-structure)
15. [Credits and licence](#credits-and-licence)

---

## Why I built this

Commercial gyms reset their walls every few weeks. Grades are set by one person's judgement and vary from gym to gym. Climbers keep logs in notes apps or not at all.

Training boards like the MoonBoard already have apps and research on grade prediction, but only because every board has the **same holds in the same places**. A normal gym wall has none of that. Beta works from a photo of *any* wall.

---

## What it does

| Feature | What you see |
|---|---|
| **Hold detection** | Every hold outlined on your photo |
| **Route grouping** | Holds of the same colour grouped into routes. Tap to fix mistakes, and mark start and top holds. |
| **Grade estimate** | A grade range with confidence (for example *V3–V4, likely V4*) from the route's geometry |
| **Gym calibration** | Estimates shift towards your gym's grading as climbers confirm grades |
| **Send tracker** | Log attempts, flashes and sends. See your grade pyramid and sessions over time. |
| **Video input** | Upload a short clip of the wall; Beta picks the sharpest frame |

---

## What already exists

| Project | What it does | How Beta differs |
|---|---|---|
| KAYA, TopLogger, Stōkt, Klimbz | Route logging, often with gym-entered routes | Beta builds the route from a photo; the gym doesn't need to enter anything |
| MoonBoard grade prediction research | An RNN reached 46.7% exact grade and 84.7% within one grade, close to human setters (about 45% and 85%). Board-to-board transfer work reports MAE 0.87. | All of it uses a **fixed board layout**. Results don't carry over to arbitrary gym walls, which is the problem Beta takes on. |
| Public hold-detection datasets (Roboflow Universe) | Labelled hold images | Used for training detection, not grading |

---

## Pipeline

```mermaid
flowchart LR
    P[Photo or video] --> F[Pick sharpest frame]
    F --> R[Rectify wall]
    R --> D[Detect + segment holds]
    D --> G[Group by colour into routes]
    G --> U[User confirms route + start / top]
    U --> X[Extract route features]
    X --> M[Grade model]
    M --> C[Gym calibration]
    C --> O[Grade range + confidence]
    O --> T[Tracker]
```

1. **Frame selection.** For video, score frames by sharpness (variance of the Laplacian) and keep the best.
2. **Wall rectification.** The user taps the four corners of the wall panel. A homography flattens the photo so distances are comparable. The gym's wall height (entered once per gym) converts pixels to metres.
3. **Hold detection and segmentation.** Mask R-CNN (torchvision) fine-tuned on public hold datasets returns a mask per hold. Volumes are a separate class.
4. **Route grouping.** Take each mask's median colour in CIELAB space (closer to how people see colour than RGB) and cluster. Holds near a cluster boundary are shown as uncertain, so the user can tap to reassign them.
5. **Confirmation.** The user picks a route, checks its holds and marks the start and top. This is the only manual step, and it takes a few taps.
6. **Features.** Computed from the confirmed holds (see [Grade model](#grade-model)).
7. **Grade + calibration.** Predict, then adjust with the gym's learned offset.

---

## Grade model

### Features per route

| Feature | Why it matters |
|---|---|
| Number of holds | Fewer holds usually means bigger moves |
| Mean, max and spread of move distances (metres, start to top along a nearest-neighbour path) | Reach and dynamic moves |
| Max distance relative to the climber's height (optional) | The same route plays differently for different heights |
| Hold size (mask area in m²), smallest and median | Small holds are harder to use |
| Wall angle (picked per wall: slab, vertical, 20°, 40° overhang) | Steepness drives difficulty |
| Route height and lateral travel | Longer and traversing routes are harder |
| Count of volumes | Changes how holds are used |

### Model

- Gradient-boosted trees (scikit-learn `HistGradientBoostingClassifier`) over grades as ordered classes.
- Output: a probability for each grade, shown as the most likely grade plus a range covering 80% probability.
- Trees instead of a deep model: the dataset is small, the features are meaningful, and feature importances explain predictions ("hard because of a 1.9 m move on small holds").

### Gym calibration

Every gym grades a little differently. When climbers log a send, they can confirm or adjust the grade. Beta keeps a per-gym, per-wall-angle offset (a shrunk average of *confirmed − predicted*) and applies it to new predictions. A gym with no confirmations uses no offset.

---

## Tracker

- **Log:** route (from a photo or picked from the gym's current set), attempts, result (*flash*, *send*, *project*), date, optional notes.
- **Views:** grade pyramid, sends per session, hardest send per month, attempts-to-send per grade.
- **Gym sets:** a confirmed route is saved to the gym's current set, so the next climber can pick it instead of photographing it. When the gym resets a wall, routes on it are archived.

---

## Evaluation

Each part is measured separately, so a failure can be traced to the step that caused it.

| Step | Metric | Compared against |
|---|---|---|
| Hold detection | Mask mAP@50, recall on small holds | Off-the-shelf COCO model (no fine-tuning) |
| Route grouping | Adjusted Rand index vs hand-labelled routes; taps needed to fix | Plain k-means in RGB |
| Grade | Exact accuracy, within-one-grade accuracy, MAE in grades | (1) the gym's most common grade, (2) linear model on hold count only |
| Calibration | MAE before vs after the gym offset, as confirmations grow | No calibration |

**Leak-proof splits.** Photos of the same wall look alike, so test routes come from **walls never seen in training**, not just new photos of known walls. A random photo split would report a score that's too good.

```bash
python -m beta.eval --config configs/eval.yaml
```

The command writes `reports/eval.md` with every table above, plus the confusion matrix and calibration curve.

---

## Data

| Source | Used for | Licence |
|---|---|---|
| Roboflow Universe climbing-hold datasets | Detection training | CC BY 4.0 (per dataset pages; credited in `DATA.md`) |
| Own photos from partner gyms | Grouping and grade labels; test set | Taken with the gym's permission; not redistributed |
| Setter grades | Grade labels | Recorded from gym route cards |

`DATA.md` lists every dataset, its link, licence and how it's used.

---

## Privacy

- Before a photo is processed, a person detector runs and **blurs any people** in the frame.
- Photos are processed and discarded by default. Saving the photo with a route is opt-in.
- Logs are private to each climber unless they choose to share them.
- No location tracking: the gym is picked from a list.

---

## Run it

```bash
git clone https://github.com/aariyajanams-source/beta.git
cd beta
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m beta.download_weights      # fine-tuned detection weights
uvicorn beta.api.main:app --reload
```

Open <http://localhost:8000> on your phone (same Wi-Fi), or on desktop. The page uses the phone camera directly.

Runs on CPU. A GPU speeds up detection but isn't needed for inference.

**Train detection yourself:**

```bash
python -m beta.train_detector --config configs/detector.yaml
```

---

## API

| Method | Path | Does |
|---|---|---|
| POST | `/api/analyse` | Photo or video in → holds and suggested routes |
| POST | `/api/routes` | Save a confirmed route (holds, start, top, wall angle) |
| GET | `/api/routes/{id}/grade` | Grade probabilities + explanation |
| POST | `/api/sends` | Log an attempt or send (with optional grade confirmation) |
| GET | `/api/me/stats` | Pyramid and history |
| GET | `/api/gyms/{id}/routes` | Current set at a gym |

---

## Design decisions

| Decision | Why |
|---|---|
| **Mask R-CNN (torchvision)** for detection | BSD-licensed, so the repo can stay MIT. Masks (not boxes) give hold size and colour. |
| **CIELAB** colour clustering | Gym colours like orange and red are close in RGB but easier to separate in a space built around human vision |
| **One manual step** (confirm the route) | Fully automatic grouping fails on similar colours and worn holds. A few taps is cheaper than a wrong grade. |
| **Trees, not a neural net**, for grading | Small dataset, explainable output |
| **Grade range**, not a single number | Grades are opinions. A range is honest. |
| **Split by wall** in evaluation | Stops near-duplicate photos inflating scores |

---

## Limits

- Grade depends on more than geometry: hold texture, how a hold faces, and the moves a setter intended. Beta sees only what's in the photo.
- Taped routes (where route colour is on tape, not holds) aren't supported; grouping relies on hold colour.
- Heavily overhanging walls photographed from below distort distances even after rectification.
- Calibration needs confirmed grades. A brand-new gym gets the uncalibrated estimate.

---

## Project structure

```
beta/
├── beta/
│   ├── vision/        # frame selection, rectification, detection, colour grouping
│   ├── grading/       # features, model, calibration
│   ├── tracker/       # sends, stats, gym sets
│   ├── privacy/       # person blur
│   ├── api/           # FastAPI app + static web UI
│   ├── eval.py
│   └── train_detector.py
├── configs/
├── reports/           # generated by beta.eval
├── tests/
├── DATA.md
└── pyproject.toml
```

---

## Credits and licence

- Hold datasets from Roboflow Universe contributors (see `DATA.md`).
- MoonBoard grade-prediction research is cited as prior work only; no data or code is used.
- [MIT](LICENSE) © Aariya Jana
