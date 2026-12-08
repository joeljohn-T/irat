# Phase 2 detector comparison (Tier 1) [Measured]

Run on Kaggle (Tesla T4, ultralytics 8.4.26, torch 2.11.0+cu130, Python 3.13.16) on 8 December 2026 with `scripts/kaggle/05_compare_detectors.py`. Run time 237 s.
Saved output: private notebook https://www.kaggle.com/code/joeljohn77/irat-05-compare-detectors (version 1).
The tables here were copied from the printed SUMMARY (2 decimals). Split ID ce7bd7818deff77b. The test images were used once.

- RESULT line: comparison finished. PROBLEMS: none. YOLOv8s reproduced its test score (45.57 / 18.77)
- RT-DETR scoring bug: validation mAP@0.5 was 53.12% with the bug and 53.12% corrected (+0.00). The recorded RT-DETR validation numbers stand
- Use `test_precision_recall_fixed_thresholds.csv` for precision and recall in the paper (thresholds fixed before the test). Do not quote `precision_best_f1` / `recall_best_f1` in `test_results.csv` or `validation_results.csv`: they sit at the best point of the curve being scored
- Speed: one image at a time, file read from fast disk. Compare only within this table; script 03 (20.5 ms for YOLOv8s) read from Kaggle storage
- RT-DETR-l is not size-matched (32.0M parameters against 11.1M and 9.4M). YOLO-RD's 55.62% is on Japan images, so it is not like for like

Files: `validation_results.csv`, `thresholds_from_validation.csv`, `test_results.csv`, `test_precision_recall_fixed_thresholds.csv`, `speed.csv`.
Left on Kaggle: `predictions.json` for each model, `threshold_sweep_validation.csv`, `test_at_thresholds.csv`, `comparison_info.json`.
