# Mock Final Exam (Paper B) — Self-Marking and Corrections

Reviewed on 2026-12-15 against the 90-minute first-attempt scan [`exam/mock-final-first-attempt.pdf`](mock-final-first-attempt.pdf) (originally uploaded at commit `498cce1` as `mockfinal1.pdf`, moved to `exam/` without altering the scan).

## Self-Marking Summary

| Problem | Topic | Attempted | Estimated Score | Weekly Link |
|---|---|---|---:|---|
| 1 | Bayesian Network structure & inference | 1.A (partial), 1.C (correct); 1.B, 1.D blank | 0.90 / 2.50 | [W07](../docs/weekly/w07-genetic-algorithms.md) |
| 2 | Linear-chain CRF | Blank (ran out of time / recall gap) | 0.00 / 2.50 | [W09](../docs/weekly/w09-hmm.md), [W15](../docs/weekly/w15-logistic-crf.md) |
| 3 | Kernels & RBF SVM | Blank (ran out of time) | 0.00 / 2.50 | [W11](../docs/weekly/w11-kernel-svm.md) |
| 4 | Fisher's LDA by hand | 4.A (correct), 4.B (matrix-mult slip), 4.C (incomplete) | 1.25 / 2.50 | [W13](../docs/weekly/w13-lda.md) |
| **Total** | | | **~2.15 / 10.00** | |

---

## Problem 1 — Bayesian Network (2.5 pts)

### 1.A Factorization and Parameter Count
- **What was right:** Correctly factored $P(N, F, S, G, H, E) = P(N)P(F)P(S \mid N)P(G \mid S)P(H \mid S)P(E \mid S, F)$.
- **Missing:** Parameter count and full-table comparison:
  - Independent parameters in the BN: $P(N)$: 1, $P(F)$: 1, $P(S \mid N)$: 2, $P(G \mid S)$: 2, $P(H \mid S)$: 2, $P(E \mid S, F)$: 4 $\implies$ **12 parameters**.
  - Full joint table over 6 binary variables: $2^6 - 1 = \mathbf{63}$ independent parameters. The BN cuts parameter count by $51$ (from 63 to 12).

### 1.B d-Separation (Left Blank)
- **(i) $G \perp H \mid S$:** **True (holds).** Only path is the fork $G \leftarrow S \rightarrow H$; conditioning on $S$ blocks the fork.
- **(ii) $G \perp H$:** **False.** The fork $G \leftarrow S \rightarrow H$ is open when $S$ is unobserved.
- **(iii) $N \perp F$:** **True (holds).** Only path is $N \rightarrow S \rightarrow E \leftarrow F$; $E$ is an unobserved collider (with no observed descendants), so the path is blocked.
- **(iv) $N \perp F \mid E$:** **False.** Conditioning on the collider $E$ opens the path $N \rightarrow S \rightarrow E \leftarrow F$ (explaining away).

### 1.C Inference $P(G=1 \mid N=1)$
- **Correct:** $P(G=1 \mid N=1) = P(G=1 \mid S=1)P(S=1 \mid N=1) + P(G=1 \mid S=0)P(S=0 \mid N=1) = 0.9(0.85) + 0.2(0.15) = \mathbf{0.7950}$.

### 1.D Markov Blanket of $S$ (Left Blank)
- $\text{MB}(S) = \text{Pa}(S) \cup \text{Ch}(S) \cup \text{Pa}(\text{Ch}(S)) \setminus \{S\} = \{N\} \cup \{G, H, E\} \cup \{F\} = \mathbf{\{N, F, G, H, E\}}$.

---

## Problem 2 — Linear-Chain CRF (2.5 pts, Left Blank)

Given $x_1 = L$, $x_2 = H$; weights $\lambda_1 = 1.5$ ($y_t=D, x_t=H$), $\lambda_2 = 1.2$ ($y_t=S, x_t=L$), $\lambda_3 = 0.8$ ($t \ge 2, y_t = y_{t-1}$), $\lambda_4 = -0.2$ ($t \ge 2, y_{t-1}=S, y_t=D$).

### 2.A Active Features and Sequence Scores
| Sequence $(y_1, y_2)$ | Active at $t=1$ | Active at $t=2$ | Total Score $\sum \lambda_m f_m$ | $\exp(\text{score})$ |
|---|---|---|---:|---:|
| $(S, S)$ | $f_2$ (1.2) | $f_3$ (0.8) | **2.0** | 7.3891 |
| $(S, D)$ | $f_2$ (1.2) | $f_1$ (1.5), $f_4$ (-0.2) | **2.5** | 12.1825 |
| $(D, S)$ | none (0) | none (0) | **0.0** | 1.0000 |
| $(D, D)$ | none (0) | $f_1$ (1.5), $f_3$ (0.8) | **2.3** | 9.9742 |

### 2.B Partition Function $Z(x)$, Probabilities, and Effect of $\lambda_4$
- $Z(x) = e^{2.0} + e^{2.5} + e^{0} + e^{2.3} \approx \mathbf{30.5457}$.
- Probabilities:
  - $P(S, S \mid x) = 7.3891 / 30.5457 \approx \mathbf{0.2419}$
  - $P(S, D \mid x) = 12.1825 / 30.5457 \approx \mathbf{0.3988}$ **(most probable)**
  - $P(D, S \mid x) = 1.0000 / 30.5457 \approx \mathbf{0.0327}$
  - $P(D, D \mid x) = 9.9742 / 30.5457 \approx \mathbf{0.3265}$
- **Effect of $\lambda_4 = -0.2$:** Without $\lambda_4$, $(S, D)$ would score $2.7 > 2.3$, so $(S, D)$ still wins; $\lambda_4 = -0.2$ narrows its margin over $(D, D)$ from $0.4$ to $0.2$ without changing the winner.

### 2.C Forward-Style DP for $Z(x)$
- Direct sum for $T=10, K=6$: $K^T = 6^{10} = \mathbf{60{,}466{,}176}$ terms.
- Dynamic programming recursion (analogous to HMM Forward in [W09](../docs/weekly/w09-hmm.md)):
  - $\alpha_1(k) = \exp\!\left(\sum_m \lambda_m f_m(\text{start}, k, x_1)\right)$
  - $\alpha_t(k) = \sum_{j=1}^{K} \alpha_{t-1}(j) \exp\!\left(\sum_m \lambda_m f_m(j, k, x_t)\right)$ for $t = 2, \dots, T$
  - $Z(x) = \sum_{k=1}^{K} \alpha_T(k)$
- Cost: $O(T K^2)$; for $T=10, K=6$, approximately $T K^2 = 10 \times 36 = \mathbf{360}$ operations (exact transitions: $(T-1)K^2 = 324$).

---

## Problem 3 — Kernels (2.5 pts, Left Blank)

### 3.A Polynomial Kernel Parity and Cost
For $u = (1, 2)$, $v = (3, -1)$:
- Direct kernel: $u \cdot v = 3 - 2 = 1 \implies K(u, v) = (1 + 1)^2 = \mathbf{4}$.
- Explicit map: $\phi(u) = (1, \sqrt{2}, 2\sqrt{2}, 2\sqrt{2}, 1, 4)$, $\phi(v) = (1, 3\sqrt{2}, -\sqrt{2}, -3\sqrt{2}, 9, 1)$.
- Dot product: $1(1) + 6 - 4 - 12 + 9 + 4 = \mathbf{4}$ (exact match).
- Multiplication cost for dimension $d$: direct kernel is $O(d)$, whereas explicit $\phi(u) \cdot \phi(v)$ in $\mathbb{R}^{\binom{d+2}{2}}$ is $O(d^2)$.

### 3.B RBF Kernel and Large-$\gamma$ Limit
- $\|u - v\|^2 = (1-3)^2 + (2 - (-1))^2 = 4 + 9 = 13$.
- $\gamma = 0.1$: $K(u, v) = e^{-1.3} \approx \mathbf{0.2725}$.
- $\gamma = 2$: $K(u, v) = e^{-26} \approx \mathbf{5.109 \times 10^{-12}}$.
- As $\gamma \to \infty$, off-diagonal entries $e^{-\gamma \|x_i - x_j\|^2} \to 0$ while diagonal entries stay $1$, so the Gram matrix approaches the **identity matrix $I$**. On new windows, similarity to every training point vanishes ($K(x_n, x) \approx 0$), causing severe overfitting (memorizing training points and collapsing to default bias/majority class on unseen data, matching the W11 HAR observation at $\gamma=0.1$ in [W11](../docs/weekly/w11-kernel-svm.md)).

### 3.C XOR RBF-SVM Evaluation
At $x = (0.5, 1)$ with $\gamma = 0.5$, $\alpha = 1.34$, $b = 0$:
- $K((1,1), x) = e^{-0.5(0.25)} = e^{-0.125} \approx 0.8825$ ($t=+1$)
- $K((-1,-1), x) = e^{-0.5(6.25)} = e^{-3.125} \approx 0.0439$ ($t=+1$)
- $K((1,-1), x) = e^{-0.5(4.25)} = e^{-2.125} \approx 0.1194$ ($t=-1$)
- $K((-1,1), x) = e^{-0.5(2.25)} = e^{-1.125} \approx 0.3247$ ($t=-1$)
- $y(x) = 1.34(0.8825 + 0.0439 - 0.1194 - 0.3247) = 1.34(0.4823) \approx \mathbf{+0.6463} > 0 \implies$ classify as **$+1$**.
- **Why no linear classifier works:** The four points form an XOR configuration where the convex hulls of the $+1$ and $-1$ classes intersect at $(0, 0)$, so no single line can separate them.

---

## Problem 4 — Fisher's LDA by Hand (2.5 pts)

### 4.A Means and Within-Class Scatter $S_W$
- **100% Correct:** $m_S = (2, 2)^\top$, $m_D = (6, 5)^\top$, $m_D - m_S = (4, 3)^\top$, $S_W = \begin{pmatrix}4 & 2\\2 & 4\end{pmatrix}$.

### 4.B Optimal Direction $w$
- **Correct inverse:** $S_W^{-1} = \frac{1}{12}\begin{pmatrix}4 & -2\\-2 & 4\end{pmatrix} = \frac{1}{6}\begin{pmatrix}2 & -1\\-1 & 2\end{pmatrix}$.
- **Arithmetic error:** Computed $2(4) - 1(3)$ as $23$ instead of $5$, getting $(23/6, 1/3)^\top \propto (23, 2)^\top$.
- **Correction:**
  $$w = S_W^{-1}(m_D - m_S) = \frac{1}{6}\begin{pmatrix}2 & -1\\-1 & 2\end{pmatrix}\begin{pmatrix}4\\3\end{pmatrix} = \frac{1}{6}\begin{pmatrix}8 - 3\\-4 + 6\end{pmatrix} = \frac{1}{6}\begin{pmatrix}5\\2\end{pmatrix} \implies w_{\text{int}} = \mathbf{\begin{pmatrix}5\\2\end{pmatrix}}.$$

### 4.C Projections, Threshold, and Classification (Incomplete)
Using $w = (5, 2)^\top$:
- Static projections: $w^\top(1,2) = 9$, $w^\top(2,1) = 12$, $w^\top(3,3) = 21$; projected mean $w^\top m_S = 14$.
- Dynamic projections: $w^\top(5,4) = 33$, $w^\top(6,6) = 42$, $w^\top(7,5) = 45$; projected mean $w^\top m_D = 40$.
- Midpoint threshold: $\tau = \frac{14 + 40}{2} = \mathbf{27}$.
- New window $(4, 3)$: $w^\top(4, 3) = 5(4) + 2(3) = \mathbf{26} < 27 \implies$ classify as **Static**.

---

## Pre-Exam Revision Priorities (Before 17 Dec Final)
1. **Time management:** Allocate ~20 minutes per problem; do not stall on arithmetic or leave entire problems blank.
2. **Double-check $2 \times 2$ matrix-vector products** (cost 1.5 pts in Problem 4.B–C).
3. **Add worked micro-templates to `a4-notes-part2-final.pdf`:** d-separation 3 rules + Markov blanket formula (P1), CRF feature scoring & Forward DP $Z(x)$ (P2), RBF Gram matrix limit & XOR check (P3).
