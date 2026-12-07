# Phase 2 baseline re-test (Tier 1) [Measured]

Run on Kaggle (Tesla T4, ultralytics 8.4.26, torch 2.11.0) on 7 December 2026 with `scripts/kaggle/03_retest_baseline.py`.
Saved output: private notebook https://www.kaggle.com/code/joeljohn77/irat-03-baseline-retest (version 1).
The tables here were copied from that output (2 decimals). Split ID ce7bd7818deff77b.

- RESULT line: baseline reproduced (every check passed)
- Speed: 20.5 ms per image, 48.8 fps, including reading the image from Kaggle storage. The minor paper reported 15.3 ms and 65.5 fps, so compare speeds only within one session
- `standard` is the scoring to use for every comparison. `cut_030` is the minor paper's way and is kept only as a record
