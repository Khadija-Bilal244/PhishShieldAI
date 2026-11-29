| Model | Role | Accuracy | Precision | Recall | F1 | ROC-AUC | FNR | Latency (ms) |
|---|---|---|---|---|---|---|---|---|
| logistic_regression | baseline | 0.9927 | 0.9988 | 0.9840 | 0.9914 | 0.9970 | 0.0160 | 0.45 |
| random_forest | baseline | 0.9958 | 0.9996 | 0.9906 | 0.9951 | 0.9987 | 0.0094 | 67.04 |
| xgboost | baseline | 0.9958 | 0.9988 | 0.9914 | 0.9951 | 0.9976 | 0.0086 | 0.55 |
| hybrid_distilbert | main | 0.9978 | 1.0000 | 0.9949 | 0.9975 | 0.9987 | 0.0051 | 82.98 |
