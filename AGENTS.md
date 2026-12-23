# AGENTS.md

Notes for coding agents (and people) working in this repository.

## Commands

```bash
python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest                                # 83 tests, about 30 s, no network
beta bench --n 40 --seed 7            # detector benchmark on synthetic walls
python examples/walkthrough.py URL    # end-to-end API demo against a running `beta serve`
```

Python 3.11+. Dev dependency `httpx2` is what Starlette's TestClient needs.

## Invariants

1. **Do not add `from __future__ import annotations` to `api.py`.** FastAPI then treats the `Annotated[..., Depends]` aliases
   defined inside `create_app` as query parameters.
2. **Every DB connection comes from `db.connect`** (foreign keys, WAL, busy timeout, `check_same_thread=False`; see DESIGN.md).
3. **Never claim more than was measured.** README numbers come from `beta bench` on a seed not used for development. The
   benchmark uses drawn images; do not describe it as real-photo performance. `validated` stays False for the prior.
4. **Do not tune detector constants against the seed you report.** Develop on one seed, report another, and say what changed.
5. **Render server data with `textContent`** in `static/index.html`.
6. **Image uploads go through `imageio.decode`** (size limits before decoding, PNG/JPEG only).
7. Trainer floor (`MIN_TRAIN_ROUTES`) and the baseline comparison in `grade_model.py` exist because random labels beat the
   baseline on small samples; do not lower the floor without a better significance check.

## Adding a colour

Add the hue and tolerance to `NAMED_HUES` and `NAMED_TOL_DEG` in `vision/colours.py`, add it to `test_named_and_hex_colours` in
`tests/test_vision.py`, and check the synthetic generator can draw it.
