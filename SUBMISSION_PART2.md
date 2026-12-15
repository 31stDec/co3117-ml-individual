# SUBMISSION PART 2

- Tag: `part2-final`
- Deadline: 2026-12-15 23:59 (exactly 2 calendar days before the 2026-12-17 official final exam)
- Commit (full hash): `7449d604380f214f3cf01f1622778fef1a31e976` (deliverables commit; tagged at this submission commit)
- Report: `report/part2_final_report.pdf`
- Two-A4 exam sheet: `exam/a4-notes-part2-final.pdf` (handwritten 2-page A4 sheet used during the mock final covering Ch. 6--8: BN, HMM, SVM, PCA, LDA)
- Reproduce: Python 3.13.13, NumPy 2.5.1, scikit-learn 1.9.1 (`requirements-part1-lock.txt` / `requirements.txt`); split seed 42; run `python -m experiments.part2_post_midterm.w09_hmm` through `w15_logistic` and `python tools/check.py --checkpoint part2-final`.
- Mock final: `exam/mock-final-first-attempt.pdf` (archived at `498cce1`, moved from `mockfinal1.pdf` unchanged), `exam/mock-final-corrections.md`; midterm reflection: `exam/midterm-reflection.md`
- Cumulative comparison: `results/metrics.csv`, `results/validation_metrics.csv`, `results/w09_hmm/`..`results/w15_logistic/`, and Master Comparison Table (Table 6.1) in `report/part2_final_report.pdf`
- Known limitations and errata: Historical W05 official-test exposure and the 14 Oct Macro-F1 label-index fix are documented in `results/PART1_METRIC_AUDIT.md` and `MODEL_LOG.md`. All W09--W15 experiments reuse the six-subject validation split without reading official test files; row-wise OOB scores in W14 are optimistic across correlated windows of the same subject. `exam/a4-notes-part2-final.pdf` is the handwritten two-page sheet used during the mock final (Ch. 6--8); Ensembles/Logistic/CRF summaries are revised separately before the 17 Dec exam.

---

## Part II Verification Checklist

### Post-Midterm Models
- [x] **HMM / Sequence modeling** (Depth A core + B): own Forward and Viterbi (`src/from_scratch/hmm.py`), `numpy-ml` validation, sequence vs independent comparison (`results/w09_hmm/`)
- [x] **SVM — soft margin** (Depth B+C): margin/hinge-loss dissection (`docs/reference/W10_SVM_DISSECTION.md`), linear SVM $C$ sweep, fit-only scaling (`results/w10_svm/`)
- [x] **Kernel SVM** (Depth B+C): linear vs RBF $C$/$\gamma$ grid, kernel Gram checks, cross-model comparison (`results/w11_kernel_svm/`)
- [x] **PCA** (Depth A): own thin-SVD PCA (`src/from_scratch/pca.py`), sklearn/ML-From-Scratch checks, explained variance, reconstruction MSE, classifier-after-PCA (`results/w12_pca/`)
- [x] **LDA** (Depth C): PCA vs LDA comparison ($k \le 5$), sensitivity plot, direct SVD/shrinkage LDA (`results/w13_lda/`)
- [x] **Bagging / Boosting / AdaBoost** (Depth B+C): single trees vs Bagging (OOB), Random Forest, and SAMME AdaBoost depth 1 & 3 (`results/w14_ensemble/`), AdaBoost weight-update trace (`exercises/w14-first-attempt.pdf`)
- [x] **Logistic / Softmax** (Depth A): own Softmax Regression (`src/from_scratch/logistic.py`), contract tests (4/4 pass), MaxEnt & generative-vs-discriminative log-loss study (`results/w15_logistic/`)
- [x] **CRF** (Depth C): CRF vs HMM suitability study (`docs/weekly/w15-logistic-crf.md`, `MODEL_LOG.md`, `report/part2_final_report.pdf`)

### Weekly Evidence (W09–W15)
- [x] W09 wiki/blog post + drill + two-state commits (`969096b` -> `c833449`, tag `w09`)
- [x] W10 wiki/blog post + drill + two-state commits (`358a662` -> `1947792`, tag `w10`)
- [x] W11 wiki/blog post + drill + two-state commits (`b01f02d` -> `d0a8c71`, tag `w11`)
- [x] W12 wiki/blog post + drill + two-state commits (`94f024a` -> `5b70e8c`, tag `w12`)
- [x] W13 wiki/blog post + drill + two-state commits (`4c5fa6a` -> `dae6451`, tag `w13`)
- [x] W14 wiki/blog post + drill + two-state commits (`e7792dc` -> `382498a`, tag `w14`)
- [x] W15 wiki/blog post + drill + two-state commits + Part II synthesis (`79d45cb` -> `b63e756`, tag `w15`)

### Written-Exam Portfolio
- [x] Weekly handwritten first-attempt drills (W09–W15)
- [x] Corrections with citations (`exercises/w09-corrections.md`..`w15-corrections.md`)
- [x] `a4-notes-part2-final.pdf` — Living two-A4 exam sheet (handwritten mock-final version covering Ch. 6--8)
- [x] 90-minute mock final (`exam/mock-final-first-attempt.pdf` + `exam/mock-final-corrections.md`)
- [x] Midterm error/reflection note (`exam/midterm-reflection.md`)

### Final Deliverables
- [x] `report/part2_final_report.pdf` — Final synthesis report (8 content pages + cover + references)
- [x] `MODEL_LOG.md` complete for all models
- [x] Cumulative model comparison table (Table 6.1 in `report/part2_final_report.pdf`)
- [x] Cross-model synthesis (generative vs discriminative, bias/variance, dimensionality reduction, sequence context)
- [x] Tag `part2-final` created
