| Strategy | Precision | Recall | F1 | Worst F1 | ROC-AUC | FNR | Updates (applied by type) | Update cost (s) |
|---|---|---|---|---|---|---|---|---|
| static | 0.7414 | 0.9952 | 0.8422 | 0.7288 | 0.8289 | 0.0048 | 0 (none) | 0.0 |
| fixed_schedule | 0.8746 | 0.9856 | 0.9258 | 0.8712 | 0.9841 | 0.0144 | 4 (4x full_retrain) | 413.3 |
| tiered_drift_aware | 0.8454 | 0.9824 | 0.9056 | 0.8026 | 0.9353 | 0.0176 | 6 (5x recalibrate, 1x partial_finetune) | 19.9 |
