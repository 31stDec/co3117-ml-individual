# W15 - Generative vs. Discriminative, Logistic/MaxEnt, and CRF

Date: 2026-12-08. Depth A Softmax implementation, HAR evaluation, and Part II synthesis.

**Question I am trying to answer:** How does from-scratch Softmax Regression compare against generative models (GaussianNB, LDA) on HAR in Macro-F1 and log-loss, and how does this extend to HMM vs. CRF?

Study expectation: Discriminative Softmax Regression should achieve lower validation log-loss by optimizing $P(y \mid x)$ directly.

## A. Concept capsule

**Generative** models (Naive Bayes, LDA, HMM) learn $P(x, y) = P(y)P(x \mid y)$ and apply Bayes' rule; **discriminative** models (Logistic/Softmax, SVM, CRF) learn $P(y \mid x)$ directly. Multinomial logistic regression sets $P(y=k \mid x) = \frac{\exp(z_k)}{\sum_j \exp(z_j)}$ with $z = W^T x + b$, dual to Maximum Entropy (MaxEnt).

On sequences, **HMM** assumes conditionally independent emissions, while a **linear-chain CRF** normalizes $P(y_{1:T} \mid x_{1:T})$ globally, allowing arbitrary overlapping input features.

## B. One derivation or worked example

Subtracting $m = \max_j z_j$ shifts every logit without changing probabilities:

$$\frac{\exp(z_k - m)}{\sum_j \exp(z_j - m)} = \frac{e^{-m}\exp(z_k)}{e^{-m}\sum_j \exp(z_j)} = \frac{\exp(z_k)}{\sum_j \exp(z_j)}.$$

For $z = (100, 100, 100)$ and true class $y = 0$, shifting gives $(0, 0, 0)$, so $p = (1/3, 1/3, 1/3)$, cross-entropy loss is $-\ln(1/3) = \ln 3$, and the logit gradient is $p - e_0 = (-2/3, 1/3, 1/3)$.

See the [handwritten scan](../../exercises/w15-first-attempt.pdf) (commit `79d45cb`) and [corrections](../../exercises/w15-corrections.md).

## C. Code-to-theory trace

In [src/from_scratch/logistic.py](../../src/from_scratch/logistic.py), `softmax` applies the max-shift trick so logits of magnitude $10^3$ never overflow. `softmax_loss_grad` computes mean cross-entropy plus $\frac{\lambda}{2}\|W\|_F^2$ with exact gradients $dW = \frac{1}{n}X^T(P - Y) + \lambda W$ and $db = \frac{1}{n}\sum_i (P_i - Y_i)$, verified against finite differences in [test_logistic.py](../../tests/contract/test_logistic.py) (4/4 pass). `SoftmaxRegression` trains via batch gradient descent.

## D. One controlled experiment

The [HAR experiment](../../experiments/part2_post_midterm/w15_logistic.py) uses the fixed split (5,270 fit / 15 subjects; 2,082 validation / 6 subjects; fit-only `StandardScaler`; no test reads).

| Model | Family | Val Macro-F1 | Val Acc | Val Log-Loss |
|---|---|---:|---:|---:|
| GaussianNB | Generative | 0.7224 | 0.7363 | 7.1527 |
| LDA (SVD) | Generative | 0.9643 | 0.9678 | 0.4930 |
| Own Softmax (`reg=0.001`) | Discriminative | 0.9463 | 0.9515 | 0.1287 |
| sklearn LR (`C=1.0`) | Discriminative | 0.9543 | 0.9577 | 0.1161 |

[Metrics](../../results/w15_logistic/metrics.csv) and [plot](../../results/w15_logistic/gen_vs_disc.png) are archived. Although LDA achieves the highest Macro-F1 (0.9643), both Softmax models achieve roughly 4x lower log-loss (0.1287 and 0.1161 vs. 0.4930).

## E. Failure / misconception

1. *High accuracy implies calibrated probabilities:* GaussianNB (log-loss 7.15) and even high-F1 LDA (log-loss 0.49) produce overconfident posteriors when feature correlations violate generative assumptions.
2. *Unshifted softmax overflow:* Computing $\exp(1000)$ directly yields `inf/inf = NaN`; max-shifting is mandatory.
3. *CRF vs. HMM on HAR:* HAR windows have 561 correlated features per step, making HMM's emission independence restrictive; a linear-chain CRF suits rich overlapping window features better at higher training cost.

## F. Written-exam capsule

- Generative: learns $P(x, y)$ (NB, LDA, HMM); Discriminative: learns $P(y \mid x)$ (Logistic/MaxEnt, CRF).
- Max-shift trick prevents softmax overflow without changing probabilities.
- Cross-entropy logit gradient is simply $p - e_y$.
- CRF relaxes HMM's observation-independence assumption via global sequence normalization.

## G. Reflection

Implementing Softmax Regression from scratch and contrasting it with GNB and LDA ties together the full course: generative assumptions can help sample efficiency (LDA), while discriminative objectives dominate probability calibration.

## H. Inquiry trail

Antigravity AI Assistant drafted the drill, assisted the NumPy Softmax implementation and HAR experiment, and helped draft this post. Verified against HCMUT slides, Bishop PRML Ch. 4, contract tests, and sklearn 1.9.1 runs in [AI_USE](../../AI_USE.md).
