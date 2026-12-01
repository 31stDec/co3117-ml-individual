# W14 - Bagging, Boosting, and AdaBoost Review and Corrections

Reviewed on 2026-12-01 against the three-page [handwritten scan](w14-first-attempt.pdf), archived at `e7792dc`. The original scan is unchanged. Its commit identifies the reviewed artifact, not pre-AI provenance.

## Q1 - Bagging vs Boosting

All three comparisons are accurate.

- **Training strategy:** Bagging trains base learners independently in parallel on bootstrap resamples; Boosting trains learners sequentially so each round focuses on prior errors.
- **Bias–variance effect:** Bagging primarily reduces variance; Boosting primarily reduces bias.
- **Typical base learners:** Deep, unpruned trees (low bias, high variance) for Bagging; shallow trees or decision stumps (high bias, low variance) for Boosting.

**Clarification:** Because bootstrap resamples overlap, bagged trees remain positively correlated, so averaging reduces variance without driving it to zero. Random Forests add random feature subsampling at each split to further decorrelate trees.

## Q2 - AdaBoost Formulas

All four equations and edge-case explanations are correct:

- Weighted error: $\epsilon_t = \sum_{i=1}^{n} w_i^{(t)} \mathbb{I}(h_t(x_i) \ne y_i)$.
- Learner weight: $\alpha_t = \frac{1}{2}\ln\!\left(\frac{1-\epsilon_t}{\epsilon_t}\right)$.
- Sample weight update: $w_i^{(t+1)} = \frac{w_i^{(t)} \exp(-\alpha_t y_i h_t(x_i))}{Z_t}$ with $Z_t = \sum_{j=1}^{n} w_j^{(t)} \exp(-\alpha_t y_j h_t(x_j))$.
- Final classifier: $H(x) = \operatorname{sign}\!\left(\sum_{t=1}^{T} \alpha_t h_t(x)\right)$.
- Edge cases: $\epsilon_t = 0.5 \implies \alpha_t = 0$ (zero vote); $\epsilon_t > 0.5 \implies \alpha_t < 0$ (inverted vote).

**Implementation note:** In practice, binary AdaBoost stops early or flips the weak learner when $\epsilon_t \ge 0.5$, and guards against $\epsilon_t = 0$ where $\ln\!\left(\frac{1-\epsilon_t}{\epsilon_t}\right)$ diverges. Multi-class SAMME (used in scikit-learn) adds $\ln(K-1)$ so the weak-learner threshold becomes $\epsilon_t < 1 - 1/K$.

## Q3 - One-Round AdaBoost Calculation

All arithmetic steps are 100% correct:

- $\epsilon_1 = w_4^{(1)} = 0.25$.
- $\alpha_1 = \frac{1}{2}\ln\!\left(\frac{1-0.25}{0.25}\right) = \frac{1}{2}\ln 3$, so $e^{\alpha_1} = \sqrt{3}$ and $e^{-\alpha_1} = \frac{1}{\sqrt{3}}$.
- Unnormalized weights: $\tilde{w}_{1,2,3}^{(2)} = \frac{0.25}{\sqrt{3}}$ and $\tilde{w}_4^{(2)} = 0.25\sqrt{3}$.
- Normalization constant: $Z_1 = 3\left(\frac{0.25}{\sqrt{3}}\right) + 0.25\sqrt{3} = 0.5\sqrt{3}$.
- Normalized weights: $w_1^{(2)} = w_2^{(2)} = w_3^{(2)} = \frac{1}{6}$ and $w_4^{(2)} = \frac{1}{2}$.

Notice that total weight splits evenly ($3 \times \frac{1}{6} = \frac{1}{2}$ vs $\frac{1}{2}$) between previously correct and misclassified samples, which forces the next weak learner to treat the two groups with equal weight.

## Q4 - Out-of-Bag Samples and Noise Sensitivity

Both parts are correct and clearly stated:

- **OOB limit:** Each draw with replacement avoids a specific point with probability $1 - \frac{1}{N}$. Across $N$ independent draws, $P(\text{OOB}) = \left(1 - \frac{1}{N}\right)^N \to e^{-1} \approx 0.3679 \approx 36.8\%$ as $N \to \infty$.
- **Noise sensitivity:** Exponential reweighting compounds weights on repeatedly misclassified outliers or mislabeled samples, pulling subsequent weak learners toward noise. Bagging samples uniformly and averages across trees, making it more robust to label noise.

## Review Outcome

No arithmetic or conceptual errors were found across Q1–Q4. Only minor clarifications (tree correlation in Bagging, $\epsilon_t = 0$ / SAMME note) were added for completeness.

Verification: direct recalculation, HCMUT ensemble lecture slides, Bishop PRML Ch. 14, and HAR checks in `results/w14_ensemble/audit.json`.
