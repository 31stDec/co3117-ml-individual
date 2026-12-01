# W14 - Bagging, Boosting, and AdaBoost

Date: 2026-11-30. Depth B/C study and HAR evaluation.

**Question I am trying to answer:** On 6-class HAR, how do Bagging and AdaBoost differ in reducing error from single trees, and how sensitive is AdaBoost to base-learner depth?

Study expectation: Bagging should reduce the variance of full trees, while AdaBoost should reduce the bias of shallow trees once base learners are expressive enough for 6 classes.

## A. Concept capsule

**Bagging** trains high-variance models (deep trees) in parallel on bootstrap resamples of size $N$ drawn with replacement, averaging predictions to cut variance. **Boosting** trains weak learners sequentially, increasing weights on misclassified samples to cut bias.

In binary **AdaBoost** ($y_i \in \{-1, +1\}$), round $t$ computes weighted error $\epsilon_t = \sum_{h_t(x_i) \ne y_i} w_i^{(t)}$, sets $\alpha_t = \frac{1}{2}\ln\!\left(\frac{1-\epsilon_t}{\epsilon_t}\right)$, updates $w_i^{(t+1)} \propto w_i^{(t)} \exp(-\alpha_t y_i h_t(x_i))$, and predicts $H(x) = \operatorname{sign}\!\left(\sum_t \alpha_t h_t(x)\right)$.

## B. One derivation or worked example

With $n=4$ uniform weights ($w_i^{(1)} = 0.25$), suppose $h_1$ gets 3 points right and misses point 4. Then $\epsilon_1 = 0.25$ and $\alpha_1 = \frac{1}{2}\ln 3$. Unnormalized weights are $0.25/\sqrt{3}$ (correct) and $0.25\sqrt{3}$ (wrong), summing to $0.5\sqrt{3}$. Normalizing yields $w^{(2)} = (1/6, 1/6, 1/6, 1/2)$, splitting total weight evenly ($0.5$ vs $0.5$).

In Bagging, the chance a sample is omitted from one bootstrap draw is $(1 - 1/N)^N \to e^{-1} \approx 36.8\%$ (Out-of-Bag).

See the [handwritten scan](../../exercises/w14-first-attempt.pdf) (commit `e7792dc`) and [corrections](../../exercises/w14-corrections.md).

## C. Code-to-theory trace

In scikit-learn 1.9.1, `BaggingClassifier` resamples rows with replacement (`bootstrap=True`) and tracks OOB accuracy. `AdaBoostClassifier` uses multi-class SAMME with $\alpha_t = \ln\!\left(\frac{1-\epsilon_t}{\epsilon_t}\right) + \ln(K-1)$, requiring accuracy above $1/K$. Tree splits are scale-invariant, so no `StandardScaler` is applied.

## D. One controlled experiment

The [HAR experiment](../../experiments/part2_post_midterm/w14_ensemble.py) uses 5,270 fit windows (15 subjects) and 2,082 validation windows (6 subjects); official test files are not read.

| Model | Depth | $M$ | Val Macro-F1 | Val Acc | OOB Acc |
|---|---:|---:|---:|---:|---:|
| Single stump | 1 | 1 | 0.2270 | 0.3650 | — |
| Single tree | 3 | 1 | 0.7219 | 0.7848 | — |
| Single full tree | None | 1 | 0.8738 | 0.8770 | — |
| Bagging | None | 30 | 0.9295 | 0.9323 | 0.9658 |
| Random Forest | None | 50 | 0.9204 | 0.9270 | 0.9774 |
| AdaBoost | 1 | 100 | 0.5171 | 0.6321 | — |
| AdaBoost | 3 | 100 | 0.9344 | 0.9404 | — |

[Metrics](../../results/w14_ensemble/metrics.csv) and [plot](../../results/w14_ensemble/ensemble_sensitivity.png) are archived. Bagging lifts a full tree from 0.8738 to 0.9295 F1; depth-3 AdaBoost lifts a 0.7219 tree to 0.9344 F1.

## E. Failure / misconception

1. *Stumps always suffice:* Depth-1 AdaBoost underfits 6-class HAR (0.5171 F1) because one split cannot separate six classes; depth-3 fixes this.
2. *OOB equals subject generalization:* Bagging OOB (0.9658) exceeds validation accuracy (0.9323) because row-level bootstrapping shares correlated windows from the same subject across in-bag and OOB.
3. *Noise sensitivity:* Exponential reweighting makes AdaBoost focus on mislabeled outliers, unlike Bagging.

## F. Written-exam capsule

- Bagging: parallel, bootstrap ($e^{-1} \approx 36.8\%$ OOB), deep trees, cuts variance.
- AdaBoost: sequential, shallow trees, cuts bias; $\alpha_t = \frac{1}{2}\ln\frac{1-\epsilon_t}{\epsilon_t}$.
- $\epsilon_t = 0.5 \implies \alpha_t = 0$; $\epsilon_t > 0.5 \implies \alpha_t < 0$.
- Normalized weights split $0.5$ / $0.5$ between correct and wrong points.

## G. Reflection

HAR cleanly separates variance reduction (Bagging) from bias reduction (depth-3 AdaBoost) and shows why naive OOB overstates accuracy on grouped windows.

## H. Inquiry trail

Antigravity AI Assistant drafted the drill, scripted the HAR experiment, and assisted this post. Verified against HCMUT slides, Bishop PRML Ch. 14, and sklearn 1.9.1 runs in [AI_USE](../../AI_USE.md).
