# W15 - Logistic Regression, MaxEnt, and CRF Review and Corrections

Reviewed on 2026-12-08 against the two-page [handwritten scan](w15-first-attempt.pdf), archived at `79d45cb`. The original scan is unchanged. Its commit identifies the reviewed artifact, not pre-AI provenance.

## Q1 - Generative vs. Discriminative Models

The core distinction, examples, and advantages are correct:

- Generative models learn $P(x, y) = P(y)P(x \mid y)$ (e.g., Naive Bayes, LDA, HMM); discriminative models learn $P(y \mid x)$ or a direct decision boundary (e.g., Logistic/Softmax Regression, SVM, CRF).
- **Wording & qualification:** "generate synthesis samples" should read "generate synthetic samples." Also, discriminative models do not universally beat generative models in accuracy on every dataset; on HAR, generative LDA reaches slightly higher validation Macro-F1 (0.9643) than Logistic Regression (0.9543), while Logistic Regression achieves ~4x better probability calibration (log-loss 0.1161 vs. 0.4930).

## Q2 - Softmax and Numerical Stability

The softmax formula and algebraic invariance proof are both correct:

$$\frac{e^{z_k - m}}{\sum_{j=1}^K e^{z_j - m}} = \frac{e^{-m} e^{z_k}}{e^{-m} \sum_{j=1}^K e^{z_j}} = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}.$$

**Missing explanation (overflow prevention):** The scan stopped after proving invariance and omitted *why* shifting prevents overflow. Since $m = \max_j z_j$, every shifted logit satisfies $z_j - m \le 0$, so $e^{z_j - m} \in (0, 1]$ never overflows even for large logits (e.g., $z_j = 1000$). Moreover, at least one entry equals $e^0 = 1$, guaranteeing the denominator is at least $1$ and preventing both $\infty/\infty = \text{NaN}$ and division by zero.

## Q3 - Softmax Loss and Gradient Calculation

All numerical answers are 100% correct:

- $p = \left(\frac{1}{3}, \frac{1}{3}, \frac{1}{3}\right)$
- $\mathcal{L} = -\ln\!\left(\frac{1}{3}\right) = \ln 3 \approx 1.0986$
- $\frac{\partial \mathcal{L}}{\partial z} = p - e_0 = \left(-\frac{2}{3}, \frac{1}{3}, \frac{1}{3}\right)$

**Minor notation typo:** Line 1 wrote `z = m = (0, 0, 0)` instead of `z - m = (0, 0, 0)`.

## Q4 - HMM vs. Linear-Chain CRF

The modeling difference between joint HMM $P(x_{1:T}, y_{1:T})$ and conditional linear-chain CRF $P(y_{1:T} \mid x_{1:T})$ is stated accurately ("global partition" should read "global partition function $Z(x)$").

**Incomplete final sentence:** The scan ended mid-phrase (*"so it can incorporate arbitrary overlapping."*). Completed statement: because CRF does not assume observations are conditionally independent given hidden states, it can incorporate **arbitrary overlapping or global input features across the entire sequence** (such as multi-window sensor features), and its global normalization $Z(x)$ avoids the label-bias problem of locally normalized sequence models.

## Review Outcome

All Q3 arithmetic and the main Q1/Q2/Q4 concepts are correct. The main additions are the overflow-prevention explanation in Q2, the minor `z - m` notation fix in Q3, and completing the truncated CRF advantage sentence in Q4.

Verification: direct recalculation, HCMUT lecture slides, Bishop PRML Ch. 4, `tests/contract/test_logistic.py` (4/4 pass), and HAR checks in `results/w15_logistic/audit.json`.
