# MODEL_LOG

One block per model family (assignment Section 9.1). Copy the block below.

## Template

### <Model name>, Chapter <n>, depth <A/B/C>

- Objective / factorization / decision rule:
- Assumptions, inductive bias, expected failure modes:
- Representation and preprocessing:
- Own pre-reference commit; reference code consulted (repository, file, function, commit or version):
- Hyperparameters and selection procedure:
- Primary / secondary metrics, runtime, model size:
- Diagnostic plot or table; focused experiment:
- Error and limitation analysis; use-case fit:
- Exam-ready paragraph (no code):

---

## Logged Models

### Majority & Random Baselines, Chapter 1, depth Baseline
- Objective / factorization / decision rule: Majority baseline always predicts the most frequent training class ($y = \text{argmax}_c N_c$, which is class 6 LAYING). Random baseline samples classes from empirical training prior distribution $P(y=c)$.
- Assumptions, inductive bias, expected failure modes: Naive lower-bound benchmarks assuming feature data contains zero predictive signal. Fails dramatically on balanced multiclass problems.
- Representation and preprocessing: Raw integer class labels $\{1, \dots, 6\}$; feature data ignored.
- Own pre-reference commit; reference code consulted: `ec63e23`; custom implementation in `experiments/part1_pre_midterm/w05_baseline.py`.
- Hyperparameters and selection procedure: Random seed 42.
- Primary / secondary metrics, runtime, model size: Majority: Macro-F1 = 0.0514, Accuracy = 0.1822; Random: Macro-F1 = 0.1618, Accuracy = 0.1639; Both baselines require negligible fitting time.
- Diagnostic plot or table; focused experiment: Reported in `results/metrics.csv` and `docs/weekly/w05-perceptron-ann.md`.
- Error and limitation analysis; use-case fit: Serves as sanity floor; cannot distinguish dynamic activities (Walking, Walking Upstairs) from static postures (Sitting, Standing).
- Exam-ready paragraph (no code): Majority class prediction establishes the absolute trivial performance floor for classification. In an imbalanced or multi-class setting, accuracy can be misleading, but Macro-F1 severely penalizes trivial majority guessing because recall on all minority classes drops to zero. A valid machine learning model must convincingly surpass both majority and stratified empirical baselines.

### MultiClassPerceptron (One-vs-Rest), Chapter 4, depth A
- Objective / factorization / decision rule: Binary Perceptron uses step threshold $\hat{y} = \text{sign}(w \cdot x + b)$, updated strictly on error: $w \leftarrow w + \eta y x$, $b \leftarrow b + \eta y$. Multi-class extension trains 6 One-vs-Rest binary perceptrons and predicts $\hat{c} = \arg\max_{k \in \{1,\dots,6\}} (w_k \cdot x + b_k)$.
- Assumptions, inductive bias, expected failure modes: Assumes linear separability per binary OvR split. Inductive bias is a linear hyperplane separating each class from the rest. Expected failure mode: cycling without convergence on non-linearly separable or overlapping distributions.
- Representation and preprocessing: 561-dimensional smartphone inertial feature vector; Standard z-score scaling fit strictly on train split ($X' = (X - \mu)/\sigma$).
- Own pre-reference commit; reference code consulted: `48b97e7`; Tom Mitchell (1997) *Machine Learning*, Chapter 4, Section 4.5.
- Hyperparameters and selection procedure: Learning rate $\eta = 0.01$, max epochs = 100, random seed = 42; historical fixed configuration. The original sweep evaluated the test set and was not a valid validation procedure. On 14 Oct, a subject-held-out validation sweep gave identical predictions at all five positive learning rates; no improvement from learning-rate tuning was demonstrated.
- Primary / secondary metrics, runtime, model size: 14 Oct fixed-configuration rerun: test Macro-F1 = 0.9545, test accuracy = 0.9539 (previously exposed test); validation Macro-F1 = 0.9496; Rerun training time = 7.09s; Model size = 6 weight vectors $\times$ 561 floats + 6 biases (~27 KB).
- Diagnostic plot or table; focused experiment: Validation sweep and confusion matrices in `results/perceptron_validation_audit.json`; AND vs XOR synthetic boundary checks in `src/from_scratch/perceptron.py`.
- Error and limitation analysis; use-case fit: The fixed linear model performs well on these engineered features; this result alone does not establish why separation works. Main residual confusion occurs between Sitting and Standing due to subtle acceleration differences.
- Exam-ready paragraph (no code): The classic Perceptron is a linear threshold classifier that updates weights only when an example is misclassified. According to the Perceptron Convergence Theorem, it is guaranteed to locate a separating hyperplane in finite steps if the data is linearly separable, but cycles indefinitely when classes overlap. To solve multi-class problems such as human activity recognition, the One-vs-Rest paradigm trains independent binary detectors and resolves competitive classification by taking the maximum continuous signed distance to each decision boundary.

### GaussianNB, Chapter 6, depth A
- Objective / factorization / decision rule: MAP classification under conditional independence: $\hat{y} = \arg\max_c \log P(c) + \sum_j \log P(x_j|c)$. Each feature likelihood is a univariate Gaussian $\mathcal{N}(\mu_{cj}, \sigma^2_{cj})$.
- Assumptions, inductive bias, expected failure modes: Assumes features are conditionally independent given the class. Inductive bias is axis-aligned Gaussian clusters. Expected failure: correlated features (e.g. polynomial interactions) degrade probability calibration, though ranking may remain correct.
- Representation and preprocessing: Continuous feature vectors; no mandatory scaling (generative model). Population per-class variance (ddof=0) with smoothing based on the largest feature variance over all fit rows, including between-class variation.
- Own pre-reference commit; reference code consulted: `b60f5c5`; sklearn source (`sklearn.naive_bayes.GaussianNB`); Tom Mitchell (1997) Chapter 6.
- Hyperparameters and selection procedure: `var_smoothing=1e-9` (default); no tuning needed for contract tests.
- Primary / secondary metrics, runtime, model size: HAR validation Macro-F1 0.722378, accuracy 0.736311; sklearn prediction agreement 100%; log-posterior difference about 5.59e-9. Fit time 0.0228 s in the metric audit; means and variances require 6 x 561 x 2 floats plus priors.
- Diagnostic plot or table; focused experiment: Comparison table in `docs/weekly/w06-naive-bayes.md` Section D.
- Error and limitation analysis; use-case fit: GNB is fast ($O(ndk)$) and works well on high-dimensional data with approximately independent features. Poor calibration on correlated features but decision boundaries remain robust for classification.
- Exam-ready paragraph (no code): Gaussian Naive Bayes classifies by computing MAP posteriors under a conditional-independence assumption, modelling each feature per class as a univariate Gaussian with population variance. Variance smoothing adds a data-scaled epsilon to prevent singularity on constant features. Despite the naive independence assumption, GNB is competitive because correct posterior ranking suffices for classification accuracy. Training is a single pass computing per-class sufficient statistics, making it one of the fastest supervised learners.


### Continuous Decision Tree, Chapter 2, depth B

- Objective / decision rule: Recursively maximize information gain, H(parent) - weighted child entropy; predict the majority training class at each leaf.
- Assumptions / inductive bias / failure modes: Axis-aligned partitions, piecewise-constant predictions; deep trees can memorize fit subjects and vary with split ties.
- Representation / preprocessing: All 561 continuous HAR features, no scaling; the same 15/6 outer subject split as other validation models.
- Provenance / reference: Existing impurity core in `src/from_scratch/tree_split.py`; new Codex-assisted adapter in `src/reference_adapters/decision_tree.py`. Saved MIT ML-From-Scratch source, exact hashes and line mapping in `docs/reference/DISSECTION.md`.
- Hyperparameters / selection: Prespecified unlimited versus max_depth=6, then min_samples_leaf=20; no post-hoc final-test selection. sklearn entropy-tree ccp_alpha=0 versus 0.002 is a separate pruning benchmark.
- Metrics / runtime / size: Adapted full: train F1 1.0000, validation F1 0.862417, depth 14, 100 leaves. Depth six: train F1 0.9529, validation F1 0.871938, 38 leaves. Leaf size 20: validation F1 0.854601, 54 leaves. sklearn pruning reduces 100 to 65 leaves but validation F1 falls 0.881521 to 0.870621. Exact times and validation accuracy are in `results/tree_validation_audit.json`.
- Diagnostic / focused experiment: `results/figures/tree_stopping_pruning.png`; controlled depth, child-size and pruning comparisons. Top adapted features are tBodyAccJerk-std()-X, tGravityAcc-min()-X and fBodyAccMag-std(). Feature indices disambiguate repeated HAR names.
- Error / limitation / use-case fit: Per-run confusion matrices and the largest directed confusion are saved. Depth restriction helps this holdout slightly, while other regularizers do not. sklearn and the adaptation need not resolve tied features identically. One holdout is insufficient to establish an optimal tree setting.
- Exam-ready paragraph: A decision tree partitions feature space by greedily reducing label impurity. Pure fit leaves can overfit. Early stopping limits depth or leaf size; post-pruning trades fit loss against complexity. Each intervention should be evaluated on validation subjects rather than assumed to improve generalization.

### NumPy MLP / Backpropagation, Chapter 3, depth A core

- Objective / decision rule: Minimize mean multiclass cross-entropy with tanh hidden units and stable softmax output; predict the largest class probability.
- Assumptions / inductive bias / failure modes: Nonlinear parametric classifier; optimization depends on initialization and learning dynamics. More hidden units can fit noise and do not guarantee better validation.
- Representation / preprocessing: All 561 features, z-score fitted on outer fit rows only; six output classes. One hidden layer, widths 32 and 64.
- Provenance / reference: Existing explicit forward/backward core in `src/from_scratch/mlp.py`, with numerical-gradient contract tests. New Codex-assisted mini-batch SGD wrapper in `src/nn_training.py`. These new experiments are not the historical HW3 sklearn/Adam runs.
- Hyperparameters / selection: Prespecified widths 32/64, lr=0.05, batch=128, 60 epochs, no early stopping; paired shuffle seeds 42, 0, 1. Width is the only varied capacity setting.
- Metrics / runtime / size: Width 32: validation F1 mean 0.949486, sample SD 0.008478, 18,182 parameters, mean fit time 1.24 s. Width 64: mean 0.950444, SD 0.004050, 36,358 parameters, mean time 2.10 s. Individual train/validation accuracy and F1 are in `results/mlp_validation_audit.json`.
- Diagnostic / focused experiment: `results/figures/mlp_capacity.png` and 60-epoch train/validation loss histories. Core gradients match numerical differentiation in the provided contract tests; a new synthetic training test verifies loss reduction and classification.
- Error / limitation / use-case fit: All confusion matrices and largest directed error counts are saved. Width 64 fits training data better in all three seed pairs, but two pairs favor width 32 on validation. The 0.001 mean advantage is smaller than observed seed variation; no robust capacity benefit is established. BLAS is limited to one thread for paired runtimes.
- Exam-ready paragraph: Backpropagation applies the chain rule from the output loss to each layer's weights. Nonlinear hidden activations allow boundaries a single linear classifier cannot represent. Mini-batch SGD uses batch gradients to update parameters. Capacity affects fit and computation, while generalization must be checked separately.

### Genetic Algorithm Feature Selection, Chapter 5, depth B

- Objective / decision rule: Search binary feature masks; fitness = inner validation Macro-F1 - 0.02 * selected_count/12. Predict activities using GaussianNB with the chosen feature subset.
- Assumptions / inductive bias / failure modes: Random bounded search can converge prematurely, and a good inner-validation mask may transfer poorly to other subjects. The fitness trades performance for compression.
- Representation / preprocessing: Twelve candidate features ranked by ANOVA on inner-fit rows only. Inner split uses 11/4 subjects within the 15 outer-fit subjects; final mask refit uses all outer-fit rows and is evaluated on the same six outer validation subjects. No final-test files are read.
- Provenance / reference: Codex-assisted adaptation of MIT ML-From-Scratch target-string GA to feature masks; attribution, source hash, tournament-selection change, empty-mask repair, caching and elite-retention mapping in `docs/reference/DISSECTION.md`.
- Hyperparameters / selection: Population 16, 12 evaluated generations, mutation=1/12, tournament size three, seeds 42, 0, 1. Compare elite_count=0 versus 1 with paired identical initial populations. Both return the best mask seen across all generations.
- Metrics / runtime / size: Five runs choose seven features: best inner fitness 0.674613 and outer F1 0.731027. Seed 1 with one elite chooses eight: inner fitness 0.672145 and outer F1 0.740619. All twelve candidates give outer F1 0.740683. JSON records search/refit time separately, unique fitness evaluations and selected feature names; no performance gain over all twelve is demonstrated.
- Diagnostic / focused experiment: `results/figures/ga_elitism_diversity.png`; full current-best/all-time-best fitness and normalized Hamming diversity histories in `results/ga_validation_audit.json`.
- Error / limitation / use-case fit: Elitism prevents current-generation best fitness from decreasing but is not uniformly better within the budget. Seed 1 illustrates disagreement between inner fitness ranking and outer performance. Search explores only a subset of the 12-bit space, not all 561 HAR features; three seeds do not prove optimality. Per-run confusion matrices document activity errors.
- Exam-ready paragraph: A GA represents candidate solutions as chromosomes, chooses parents, recombines their alleles and applies mutation. Encoding, fitness and operators determine its search behavior. Elitism protects a good candidate, while diversity supports exploration. Repeated seeds and held-out subjects are needed to distinguish a fortunate search from a transferable result.

### Bayesian Networks / TAN, Chapter 6, depth C structural suitability study

- Objective / factorization: P(A,B,C,D,E)=P(A)P(B)P(C|A,B)P(D|C)P(E|B). For the three-feature TAN, P(Y,X)=P(Y)P(X1|Y)P(X2|Y,X1)P(X3|Y,X2).
- Assumptions / inductive bias / failure modes: DAG-based conditional factorization; TAN permits one additional feature parent per node in a tree. It cannot represent arbitrary higher-order dependencies.
- Representation / preprocessing: Illustrative five-binary-variable CPTs verify the written derivation; HAR evidence uses continuous magnitude mean/energy on outer fit rows. The illustration is not a replacement prediction dataset.
- Provenance / reference: Handwritten W07 review, preserved scan and notation correction; assistance recorded in `AI_USE.md`. Direct numerical enumeration of all 32 states in `w07_bn.py`; no fitted TAN classifier is submitted or claimed.
- Parameters / procedure: Ten independent parameters for the specified binary graph. Fixed CPTs check the unobserved collider, conditioning on C, conditioning on descendant D, and conditioning on the chain middle node.
- Metrics / evidence: All four numerical conditional-independence checks pass; joint sum is one. HAR within-class correlations for tBodyAccMag-mean() versus tBodyAccMag-energy() range from 0.8676 to 0.9884. No TAN accuracy or runtime benchmark is claimed.
- Diagnostic / focused study: `results/bn_tan_checks.json`, the drill and `results/PART1_PRACTICE_RESULTS.md`. Correlation is measured within each class on fit rows, not inferred from aggregate correlations alone.
- Limitation / use-case fit: Strong within-class correlation challenges NB independence, but does not prove a fitted TAN would improve. Continuous TAN needs conditional density estimation; discretization would require train-only bins and sacrifices information. This is a structural suitability study rather than empirical TAN-versus-NB classification.
- Exam-ready paragraph: A Bayesian network factors the joint using each node's parents. An unobserved collider blocks a path, while evidence at the collider or its descendant can activate it. Naive Bayes requires feature independence given the class. TAN relaxes that restriction along a feature tree and pays for extra conditional parameters.

### Hidden Markov Model, W09, depth A inference core

- Objective / decision rule: Forward computes observation likelihood and filtered state probabilities. Viterbi finds the most probable complete hidden-state path.
- Assumptions / failure modes: First-order Markov transitions and conditionally independent emissions. Temporal persistence can suppress isolated errors but also propagate incorrect predictions.
- Representation / preprocessing: Six activity states; 32 observation symbols from MiniBatchKMeans on standardized HAR features. Scaler and quantizer fit only on training subjects. Sequence boundaries use subject identity and matching sensor overlap, never activity labels.
- Implementation / reference: NumPy Forward and Viterbi committed in `49f5595`. Compared with numpy-ml `MultinomialHMM` at commit `b0359af5285fbf9699d64fd5ec059493228af03e`. Equation-to-code mapping is in `docs/reference/W09_HMM_DISSECTION.md`.
- Hyperparameters / selection: Fixed 32 symbols, add-one smoothing, quantizer seeds 42, 0, 1, 2, 3. Fixed subject split with seed 42. Parameters estimated from labeled training counts, not Baum-Welch. No validation hyperparameter search.
- Metrics / runtime / size: Mean validation Macro-F1 / accuracy: independent 0.725746 / 0.727570; filtering 0.798413 / 0.801921; Viterbi 0.828615 / 0.832181. HMM stores 234 probability values, excluding scaler and quantizer. Runtime was not recorded.
- Diagnostic / focused experiment: Same pi and B across methods; compare independent inference with learned temporal transitions. Full results, confusion matrices, and predictions are in `results/w09_hmm/`. Ten automated tests and fifteen numpy-ml comparison cases pass.
- Error / limitation / use-case fit: For seed 42, Viterbi fixes 283 independent errors but introduces 103. Verified segments contain no activity changes, so results measure within-activity denoising rather than transition detection. Viterbi uses future observations; filtering is causal. Official test data was not loaded.
- Exam-ready paragraph: An HMM factors a sequence into initial, transition, and emission probabilities. Forward sums over paths; Viterbi maximizes over paths and uses backtracking. Scaling or log-space prevents numerical underflow. Normalized Forward values represent filtering probabilities rather than joint observation-state probabilities.

### Linear SVM, Chapter 7, depth B/C

- Objective / decision rule: Binary soft-margin SVM minimizes half the squared weight norm plus C times summed hinge loss. HAR uses sklearn SVC with a linear kernel and 15 one-versus-one classifiers, combined by voting.
- Assumptions / failure modes: Linear separating surfaces in scaled feature space; larger C favors training fit and can increase noise sensitivity. Similar activities can remain confused.
- Representation / preprocessing: All 561 HAR features; StandardScaler fitted on 5,270 fit windows from 15 subjects and applied to 2,082 validation windows from six other subjects. Same split as prior validation experiments; official test files not read.
- Implementation / reference: sklearn 1.9.1 SVC/libsvm, not a new solver. ML-From-Scratch source study at commit `a2806c6732eee8d27762edd6d864e0c179d8e9e8`; code mapping and source qualifications in `docs/reference/W10_SVM_DISSECTION.md`. Local experiment and review await commit; scan archived at `358a662`.
- Hyperparameters / selection: C in {0.001, 0.01, 0.1, 1, 10}, linear kernel, tol=0.001, no class weights or probability calibration. Select highest validation Macro-F1, smaller C on exact ties. Split seed 42; no redundant repeated fits of the deterministic model.
- Metrics / runtime / size: Selected C=0.01: validation Macro-F1 0.947470, accuracy 0.951969, fit Macro-F1 0.985773, 1,036 support vectors. Fit time approximately 0.276 s in one measured run. Selected fitted-array byte counts and all pairwise iteration counts are in `results/w10_svm/audit.json`; these are not total process memory.
- Diagnostic / focused experiment: `results/w10_svm/c_sensitivity.png` and `REPORT.md`; fixed-split C sensitivity. Binary dual constraints, score reconstruction, and primal-dual gap checked; HAR pairwise scores match explicit linear scores and all solvers converge.
- Error / limitation / use-case fit: Largest directed confusion is WALKING_DOWNSTAIRS to WALKING_UPSTAIRS, 42 windows; STANDING to SITTING, 23. C=10 reaches fit Macro-F1 1.0 but validation Macro-F1 falls to 0.936840. Results are tuning scores on one holdout, not a final-test estimate. Overlapping windows are correlated. RBF comparison remains for W11.
- Exam-ready paragraph: The SVM norm penalty encourages a wide margin, while hinge loss penalizes points within or across the margin. C controls their relative importance. Nonzero dual multipliers identify support vectors. A correctly classified point can have positive hinge loss. Stronger training fit does not guarantee better performance on new subjects.

### RBF SVM, Chapter 7, depth B/C -- preparation 2026-11-09

- Objective / decision: Soft-margin SVM in kernel feature space; RBF similarity is exp(-gamma times squared distance). sklearn SVC combines 15 one-versus-one classifiers for HAR.
- Representation / preprocessing: Same 561 features, 5,270 fit windows / 15 subjects and 2,082 validation windows / six subjects as W10. Fit-only StandardScaler; original test files not read.
- Implementation / reference: sklearn 1.9.1/libsvm. Existing pinned ML-From-Scratch kernel helpers executed and checked; upstream CVXOPT solver not executed. See `docs/reference/W11_KERNEL_SVM_DISSECTION.md` and `experiments/part2_post_midterm/w11_kernel_svm.py`.
- Selection: Fixed grid C={0.1,1,10}, gamma={0.0001,0.001,0.01,0.1}; highest validation Macro-F1, then smaller C/gamma on exact ties. Selected C=10, gamma=0.0001 is at the grid boundary; no globally optimal setting is claimed.
- Metrics / runtime / size: Fit Macro-F1 0.979674, validation Macro-F1 0.944692, accuracy 0.950528, 1,611 support vectors. Fit 0.543 s; validation prediction 0.838 s, single-run timings. Core model arrays contain 7,301,172 bytes, excluding preprocessing and runtime memory.
- Comparison: Reproduced W10 Linear SVM predictions exactly (Macro-F1 0.947470). Fresh GaussianNB with var_smoothing=1e-9 scores 0.722378; fit-majority baseline scores 0.052020. Same validation rows; unequal tuning budgets and previously examined holdout limit ranking claims.
- Diagnostics: All SVC fits converge. Kernel parity, polynomial feature-map identity, binary dual constraints/scores, and precomputed-kernel parity pass. Maximum binary score reconstruction error is 5.56e-16. `results/w11_kernel_svm/` contains audit, all predictions, metrics, heatmaps, and error examples.
- Failure / limitation: Largest selected-model confusion is DOWNSTAIRS to UPSTAIRS (52 windows). At C=1, gamma=0.1, fit Macro-F1 is 1.0 but validation is 0.052020. Window correlation and one tuning split preclude significance claims. No repeated deterministic training seeds or fresh test evaluation are claimed.
- Exam capsule: Kernels replace feature-space inner products. C controls violation penalties; gamma controls RBF locality. Support vectors contribute to the dual score. Scores are not calibrated probabilities. Scaling and validation-based selection are essential.
- Status: Scan archived at `b01f02d`; handwritten review, experiments, and documentation committed at `d0a8c71` on 2026-11-10. Checkpoint submission status is tracked in PROGRESS.md.

### PCA, Chapter 8, depth A -- 2026-11-17

- Objective / representation: Maximize retained variance, equivalently minimize squared reconstruction error for a fixed-dimensional orthogonal subspace of centered data. PCA is unsupervised; large variance need not indicate useful class information.
- Implementation: `src/from_scratch/pca.py` implements fit, projection and inverse projection using NumPy thin SVD. Component rows are orthonormal, ordered by decreasing variance; explained variances use s^2/(n-1). No whitening. Input and shape checks cover constant, wide and rank-deficient data.
- Preprocessing / protocol: Fit-only StandardScaler and PCA on 5,270 HAR windows / 15 subjects, applied to 2,082 validation windows / six disjoint subjects. All 561 source features; official test files not read.
- Reference: Pinned MIT ML-From-Scratch PCA/covariance source and sklearn 1.9.1 full-SVD PCA. Upstream projection omits centering and refits on every call; comparisons account for this. Source hashes, equation mapping and numerical differences are in `results/w12_pca/audit.json`.
- Controlled experiment: k={2,5,10,20,50,100,200,561}; fixed linear SVC C=0.01 from W10, no further score scaling. One full PCA fit supplies nested component prefixes. Reduced-k selection maximizes validation Macro-F1, smaller k on exact ties.
- Results: 100 components retain 95.1285% fit variance, validation reconstruction MSE 0.063233, Macro-F1 0.932203. Best tested reduced setting k=200 retains 99.4088%, MSE 0.009074, Macro-F1 0.943953, accuracy 0.949087. No-PCA and full 561-component scores are 0.947470; baseline predictions reproduce W10. The fit-only 95% threshold is 99 components.
- Runtime / evidence: At k=200, classifier fit took 0.105 s and validation prediction 0.059 s in one run; no-PCA fit took 0.263 s. These omit PCA fit/projection overhead, so they are not end-to-end speedups. Shared PCA fit timing is recorded separately in the audit. Metrics, predictions, spectrum and plot are in `results/w12_pca/`.
- Verification / limits: 31 tests passed, five unrelated contract tests skipped. PCA-specific tests all pass. Subspaces, variances and reconstructions match sklearn; centered reference scores match up to basis orientation. Reconstruction MSE decreases across nested k. One reused holdout, correlated windows and fixed classifier C limit generalization claims; no independent test estimate.
- Exam capsule: Center with the training mean, retain leading eigenvectors, project and restore the mean during reconstruction. Uncorrelated does not imply independent. Variance retention is not a guarantee of classification quality.
- Status: Scan `94f024a` committed; implementation, experiments and review committed at `5b70e8c`. Checkpoint submission is tracked in PROGRESS.md.

### Linear Discriminant Analysis, Chapter 4 / Bishop PRML Ch 4.1.4, depth B/C -- 2026-11-24

- Objective / representation: Maximize the Rayleigh quotient J(w) = (w^T S_B w) / (w^T S_W w) to find projection directions that separate class centroids while minimizing intra-class scatter. Supervised; rank(S_B) <= C - 1 limits projection to at most C - 1 dimensions.
- Implementation / reference: scikit-learn 1.9.1 LinearDiscriminantAnalysis with SVD solver. Traced centroid sphering and projection against Bishop PRML Ch 4.1.4 and HCMUT slides.
- Preprocessing / protocol: Fit-only StandardScaler and LDA on 5,270 HAR windows / 15 subjects, applied to 2,082 validation windows / six disjoint subjects. All 561 source features; official test files not read.
- Controlled experiment: Evaluated LDA dimensions k in {1, 2, 3, 4, 5} coupled with Linear SVC (C=0.01), comparing against baseline Linear SVC (561 features) and PCA (k=5). Also evaluated direct LDA classifiers (SVD and shrinkage).
- Results: At k=5, LDA + SVC achieves validation Macro-F1 0.966564 and accuracy 0.969260, outperforming both 5-component PCA (0.815499) and the full 561-feature baseline (0.947470). Direct SVD LDA classifier reaches Macro-F1 0.964329.
- Diagnostics / limitations: Metrics, predictions, and sensitivity plot archived in `results/w13_lda/`. Reused validation split; correlated windows; fixed classifier hyperparameters limit generalization claims.
- Exam capsule: Fisher criterion maximizes between-class to within-class scatter ratio. Maximum LDA components is min(D, C - 1). For two classes, w* = S_W^{-1}(mu_2 - mu_1). When N < D, S_W is singular; regularize with shrinkage. Fit projection strictly on training rows to avoid target leakage.
- Status: Scan `4c5fa6a` committed; review, experiments and weekly documentation prepared on 2026-11-24. Checkpoint submission tracked in PROGRESS.md.

### Bagging & AdaBoost Ensembles, Chapter 14 (PRML), depth B/C -- 2026-11-30

- Objective / representation: Bagging aggregates parallel deep trees trained on bootstrap resamples to reduce variance. AdaBoost (multi-class SAMME) trains shallow trees sequentially, reweighting misclassified samples exponentially to reduce bias.
- Implementation / reference: scikit-learn 1.9.1 `BaggingClassifier`, `RandomForestClassifier`, and `AdaBoostClassifier` (SAMME). Verified against HCMUT ensemble slides and Bishop PRML Ch. 14.
- Preprocessing / protocol: Raw 561 HAR features (tree splits are scale-invariant); 5,270 fit windows / 15 subjects, 2,082 validation windows / 6 disjoint subjects; official test files not read.
- Controlled experiment: Single trees (depth 1, 3, full), Bagging (full trees, M={5,15,30}, OOB enabled), Random Forest (M=50), and AdaBoost (depth 1 and 3, M={10,25,50,100} via `staged_predict`).
- Results: Single full tree reaches val Macro-F1 0.873822; Bagging (M=30) improves this to 0.929507 (OOB acc 0.965844); Random Forest (M=50) reaches 0.920407. Depth-1 AdaBoost underfits at 0.517125, while depth-3 AdaBoost (M=100) lifts a 0.721875 single tree to 0.934429 (val acc 0.940442).
- Diagnostics / limitations: Metrics, predictions, and sensitivity plot saved in `results/w14_ensemble/`. Row-level OOB overestimates subject-level generalization due to correlated windows; reused validation holdout and single seed (42) limit ranking claims.
- Exam capsule: Bagging averages high-variance learners in parallel (~36.8% OOB per tree). AdaBoost weights learners by alpha_t = 0.5 * ln((1-e_t)/e_t) and upweights errors sequentially, making it more sensitive to label noise than Bagging.
- Status: Scan `e7792dc` committed; review, experiments, and weekly documentation prepared on 2026-12-01. Checkpoint submission tracked in PROGRESS.md.

### Multinomial Logistic (Softmax) Regression, Chapter 4 (PRML), depth A -- 2026-12-08

- Objective / representation: Discriminative linear model maximizing conditional log-likelihood $P(y=k \mid x) = \operatorname{softmax}(W^T x + b)_k$ with L2 penalty $\frac{\lambda}{2}\|W\|_F^2$ (dual to Maximum Entropy under feature expectation constraints).
- Implementation / reference: From-scratch NumPy implementation in `src/from_scratch/logistic.py` (`softmax`, `softmax_loss_grad`, `SoftmaxRegression`), verified against finite-difference gradients (`tests/contract/test_logistic.py`, 4/4 pass) and scikit-learn 1.9.1 `LogisticRegression`.
- Preprocessing / protocol: Fit-only `StandardScaler` on 5,270 HAR fit windows / 15 subjects, evaluated on 2,082 validation windows / 6 disjoint subjects; official test files not read.
- Controlled experiment: Swept L2 `reg` in `{0.0, 1e-4, 1e-3, 1e-2, 1e-1}` (batch GD, `lr=0.1`, `max_iter=500`) and compared against `sklearn.linear_model.LogisticRegression(C=1.0)`, `GaussianNB`, and `LDA (SVD)`.
- Results: Best own Softmax (`reg=0.001`) achieves val Macro-F1 0.946255, accuracy 0.951489, log-loss 0.128671 (0.95s fit). sklearn LR reaches F1 0.954346, log-loss 0.116121. Generative LDA reaches higher F1 (0.964329) but 4x worse log-loss (0.492971); GaussianNB scores F1 0.722378, log-loss 7.152669.
- Diagnostics / limitations: Metrics, predictions, and comparison plot archived in `results/w15_logistic/`. Reused validation holdout, fixed GD schedule, and correlated windows limit final generalization claims.
- Exam capsule: Subtract $\max_j z_j$ before `exp` for numerical stability. Cross-entropy gradient w.r.t. logits is $p - e_y$. Discriminative training yields better-calibrated posteriors than generative models when input features are correlated.
- Status: Scan `79d45cb` committed; from-scratch code, HAR experiments, corrections, and weekly post prepared on 2026-12-08. Checkpoint submission tracked in PROGRESS.md.

### Linear-Chain CRF (Suitability Study), Chapter 8 / Sequence Synthesis, depth C -- 2026-12-08

- Objective / representation: Discriminative sequence model directly normalizing $P(y_{1:T} \mid x_{1:T}) = \frac{1}{Z(x)} \exp(\sum_t \psi_t(y_{t-1}, y_t, x_{1:T}))$ via global partition function $Z(x)$.
- Assumptions / suitability vs. HMM: Relaxes HMM's conditional independence of observations given states, allowing arbitrary overlapping or window-level features (such as HAR's 561 correlated inertial features) without double-counting evidence, while avoiding local-normalization label bias. Trade-off: requires iterative discriminative training (forward-backward per gradient step) rather than closed-form generative counting.
- Exam capsule: HMM is to Naive Bayes as linear-chain CRF is to Logistic Regression; CRF models $P(y \mid x)$ globally to support rich correlated sequence features.

## Dated correction -- 2026-10-14

The earlier metric included unused label 0. Current tables use HAR labels 1--6. Original recorded values and reproducibility limitations are preserved in `results/PART1_METRIC_AUDIT.md` and Git history. GaussianNB now uses `var_smoothing * X.var(axis=0).max()` over all fit rows. Its subject-held-out validation Macro-F1 is 0.722378, accuracy 0.736311; predictions agree 100% with the installed sklearn reference. The largest directed error is STANDING to SITTING (264 cases). Mean maximum posterior is 0.9971 while accuracy is 0.7363; log loss is 7.1509, showing that normalized posteriors are not necessarily calibrated. No final-test benchmark for GNB was added.
