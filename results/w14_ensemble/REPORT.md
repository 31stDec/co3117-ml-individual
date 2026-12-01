# W14 HAR Ensemble Experiment Report

Best tested model: `adaboost_d3_100` with validation Macro-F1 = 0.934429 (Accuracy = 0.940442).

## Summary
- Single stump (depth=1): Macro-F1 = 0.226995
- Single tree (depth=3): Macro-F1 = 0.721875
- Single full tree: Macro-F1 = 0.873822
- Bagging (30 full trees): Macro-F1 = 0.929507, OOB acc = 0.965844
- Random Forest (50 trees): Macro-F1 = 0.920407
- AdaBoost (100 stumps, depth=1): Macro-F1 = 0.517125
- AdaBoost (100 trees, depth=3): Macro-F1 = 0.934429
