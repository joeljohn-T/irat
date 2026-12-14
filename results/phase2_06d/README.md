# Phase 2, script 06d: tracking clip labelling sheets (13 Dec 2026)

Kaggle notebook `joeljohn77/irat-06d-tracking-clips` (CPU only). Sheets are not in Git (video frames, no stated licence).

- `v1/`: Version 1 (commit e9370231). Valid clips: **T1, T2 (session 101), X4 (96), X6 (103)**. X1, X3 and G1 in this version were cut from sideways frames: do not use. Sessions 90 and 97 failed (Google Drive files deleted).
- `v2/`: Version 2 (commit da431688). Clips **X1 (89), X2 (91), X3 (95), X5 (102), G1 (100)**; sideways frames turned upright. ALL CHECKS PASSED.

X2 and X5 were redrawn from sessions 91, 94, 98, 102 with `random.Random(42)` after sessions 90 and 97 were found deleted. The clip list is `data/reference/tracking_clips.csv`.
