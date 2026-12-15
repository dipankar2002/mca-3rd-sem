# Unit 2 – Linear Algebra

> **Syllabus:** Scalar, Vector, Matrix · Matrix Operations · Norms · Probability · Joint Distribution · Bayes Theorem · Expectation · Covariance
>
> **Note:** Questions in Section 8 are *practice questions based on the syllabus*, not previous-year university questions.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Detailed Theory](#2-detailed-theory)
3. [Mathematical Formulas and Derivations](#3-mathematical-formulas-and-derivations)
4. [Diagrams and Visual Representations](#4-diagrams-and-visual-representations)
5. [Solved Examples](#5-solved-examples)
6. [Algorithms and Python Implementation](#6-algorithms-and-python-implementation)
7. [Comparison Tables](#7-comparison-tables)
8. [Exam Questions and Answers](#8-exam-questions-and-answers)
9. [Unit Revision](#9-unit-revision)
10. [Final Syllabus Checklist](#10-final-syllabus-checklist)

---

## 1. Introduction

Machine Learning algorithms work on numbers. **Linear algebra** gives the language to store and transform data (scalars, vectors, matrices), and **probability** gives the language to handle uncertainty (distributions, Bayes theorem, expectation, covariance). Almost every later unit uses them:

| Concept | Where it is used later |
|---|---|
| Vectors, matrices | Feature vectors, datasets, weights of regression and neural networks |
| Matrix operations | Normal equation, forward pass of neural networks, PCA |
| Norms | Distance (KNN, K-Means), regularisation (Lasso/Ridge), SVM margin |
| Bayes theorem | Naive Bayes, Bayesian networks |
| Expectation, covariance | PCA, LDA, Gaussian models, EM |

**Overview:** scalar–vector–matrix → matrix operations → norms → probability basics → joint distribution → Bayes theorem → expectation → covariance.

---

## 2. Detailed Theory

### 2.1 Scalar, Vector, Matrix

**Scalar:** *A single numerical value.* Written in italic lowercase, e.g., *a* = 5. Example: learning rate α = 0.01.

**Vector:** *An ordered list (1-D array) of numbers.* An n-dimensional vector is written

$$\mathbf{x} = \begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_n \end{bmatrix}$$

By convention a vector is a **column vector**; its transpose is a row vector. In ML, one data sample with *n* features is a vector in $\mathbb{R}^n$.

**Matrix:** *A rectangular (2-D) array of numbers arranged in m rows and n columns*, called an **m × n** matrix. Element in row *i*, column *j* is $a_{ij}$. In ML, a dataset with *m* samples and *n* features is an **m × n matrix** (each row = one sample).

**Tensor:** an array with more than two dimensions (e.g., a colour image: height × width × 3). Scalar = 0-D tensor, vector = 1-D, matrix = 2-D.

**Special matrices**

| Matrix | Description |
|---|---|
| Square | m = n |
| Identity (I) | Square, 1s on the diagonal, 0 elsewhere; AI = IA = A |
| Diagonal | Non-zero entries only on the main diagonal |
| Zero (null) | All entries 0 |
| Symmetric | $A = A^T$ (e.g., covariance matrix) |
| Orthogonal | $A^TA = AA^T = I$, i.e., $A^{-1} = A^T$ |
| Upper / Lower triangular | Zeros below / above the diagonal |

---

### 2.2 Matrix Operations

1. **Addition / Subtraction:** only for matrices of the **same size**; done element-wise. $(A+B)_{ij} = a_{ij} + b_{ij}$.
2. **Scalar multiplication:** every element is multiplied by the scalar. $(kA)_{ij} = k\,a_{ij}$.
3. **Transpose ($A^T$):** rows become columns, $(A^T)_{ij} = a_{ji}$. An m × n matrix becomes n × m.
4. **Matrix multiplication:** A (m × n) times B (n × p) gives C (m × p), where
   $c_{ij} = \sum_{k=1}^{n} a_{ik}b_{kj}$. The **number of columns of A must equal the number of rows of B**. In general **AB ≠ BA** (not commutative), but it *is* associative and distributive.
5. **Element-wise (Hadamard) product** $A \odot B$: multiplies corresponding elements (same size needed).
6. **Dot (inner) product of vectors:** $\mathbf{a}\cdot\mathbf{b} = \sum a_i b_i = \mathbf{a}^T\mathbf{b}$ (a scalar). Two vectors are **orthogonal** if their dot product is 0.
7. **Determinant** (square matrix): a scalar giving the scaling factor of the transformation. For 2 × 2: $\det A = ad - bc$. If det = 0 the matrix is **singular** (not invertible).
8. **Inverse ($A^{-1}$):** $AA^{-1} = A^{-1}A = I$; exists only if the matrix is square and det ≠ 0. For 2 × 2: $A^{-1} = \frac{1}{ad-bc}\begin{bmatrix} d & -b \\ -c & a\end{bmatrix}$.
9. **Trace:** sum of the diagonal elements, $\mathrm{tr}(A) = \sum a_{ii}$.

**Use in ML:** the prediction of linear regression is $\hat{y} = X\mathbf{w}$ (matrix–vector product); a neural-network layer computes $\mathbf{h} = \phi(W\mathbf{x} + \mathbf{b})$; the least-squares solution uses $(X^TX)^{-1}X^T\mathbf{y}$.

---

### 2.3 Norms

**Definition:** *A norm is a function that assigns a non-negative length (size) to a vector; ‖x‖ = 0 only for the zero vector.*

**Properties of a norm:**
1. $\|\mathbf{x}\| \ge 0$ and $\|\mathbf{x}\| = 0 \iff \mathbf{x} = \mathbf{0}$
2. $\|k\mathbf{x}\| = |k|\,\|\mathbf{x}\|$ (homogeneity)
3. $\|\mathbf{x}+\mathbf{y}\| \le \|\mathbf{x}\| + \|\mathbf{y}\|$ (triangle inequality)

**Common norms**

| Norm | Formula | Meaning |
|---|---|---|
| L1 (Manhattan) | $\|\mathbf{x}\|_1 = \sum_i \lvert x_i\rvert$ | Sum of absolute values |
| L2 (Euclidean) | $\|\mathbf{x}\|_2 = \sqrt{\sum_i x_i^2}$ | Straight-line length |
| Lp | $\|\mathbf{x}\|_p = \left(\sum_i \lvert x_i\rvert^p\right)^{1/p}$ | General form, $p \ge 1$ |
| L∞ (max) | $\|\mathbf{x}\|_\infty = \max_i \lvert x_i\rvert$ | Largest absolute component |
| Frobenius (matrix) | $\|A\|_F = \sqrt{\sum_{i,j} a_{ij}^2}$ | L2 norm of a matrix |

**Uses in ML**
- **Distance:** Euclidean distance $\|\mathbf{x}-\mathbf{y}\|_2$ in KNN and K-Means.
- **Regularisation:** Ridge adds $\lambda\|\mathbf{w}\|_2^2$ (shrinks weights); Lasso adds $\lambda\|\mathbf{w}\|_1$ (drives some weights to exactly 0, giving sparsity).
- **Loss functions:** MSE is the squared L2 norm of the error vector.
- **Unit vector / normalisation:** $\hat{\mathbf{x}} = \mathbf{x}/\|\mathbf{x}\|_2$.

---

### 2.4 Probability

**Definition:** *Probability is a numerical measure (between 0 and 1) of the likelihood that an event occurs.*

$$P(E) = \frac{\text{Number of favourable outcomes}}{\text{Total number of equally likely outcomes}}$$

**Basic terms:** *Experiment* (process with uncertain outcome), *Sample space S* (set of all outcomes), *Event E* (subset of S).

**Axioms of probability**
1. $0 \le P(E) \le 1$
2. $P(S) = 1$
3. For mutually exclusive events, $P(A\cup B) = P(A) + P(B)$

**Important rules**
- Complement: $P(A^c) = 1 - P(A)$
- Addition rule: $P(A\cup B) = P(A) + P(B) - P(A\cap B)$
- **Conditional probability:** $P(A\mid B) = \dfrac{P(A\cap B)}{P(B)}$, with $P(B) > 0$ — probability of A given that B has occurred.
- Multiplication rule: $P(A\cap B) = P(A\mid B)P(B)$
- **Independent events:** $P(A\cap B) = P(A)P(B)$, equivalently $P(A\mid B) = P(A)$.
- **Total probability:** if $B_1,\dots,B_k$ partition S, $P(A) = \sum_i P(A\mid B_i)P(B_i)$.

**Random variable (RV):** a function that maps each outcome of an experiment to a number.
- **Discrete RV** — countable values; described by a **probability mass function (PMF)** $p(x) = P(X=x)$, with $\sum p(x) = 1$. Example: number on a die.
- **Continuous RV** — values in an interval; described by a **probability density function (PDF)** $f(x)\ge 0$ with $\int f(x)dx = 1$; probabilities are areas under the curve. Example: height, temperature (Normal distribution).

---

### 2.5 Joint Distribution

**Definition:** *The joint distribution of two random variables X and Y gives the probability of every combination of their values occurring together.*

- Discrete: **joint PMF** $p(x,y) = P(X=x, Y=y)$, with $\sum_x\sum_y p(x,y) = 1$.
- Continuous: **joint PDF** $f(x,y)$ with $\iint f(x,y)\,dx\,dy = 1$.

**Marginal distribution:** the distribution of one variable obtained by summing (or integrating) out the other.
$$p(x) = \sum_y p(x,y), \qquad p(y) = \sum_x p(x,y)$$

**Conditional distribution:** $p(y\mid x) = \dfrac{p(x,y)}{p(x)}$.

**Independence:** X and Y are independent if $p(x,y) = p(x)\,p(y)$ for all x, y.

**Importance in ML:** a classifier models $P(\text{class}, \text{features})$ or $P(\text{class}\mid\text{features})$; generative models (Naive Bayes) learn the joint distribution.

---

### 2.6 Bayes Theorem

**Statement:** *Bayes theorem gives the probability of a hypothesis (cause) A after observing evidence B, by revising the prior probability using the likelihood of the evidence.*

$$P(A\mid B) = \frac{P(B\mid A)\,P(A)}{P(B)}$$

| Term | Name | Meaning |
|---|---|---|
| $P(A)$ | Prior | Belief in A before seeing evidence |
| $P(B\mid A)$ | Likelihood | Probability of evidence if A is true |
| $P(B)$ | Evidence (marginal) | Overall probability of the evidence |
| $P(A\mid B)$ | Posterior | Updated belief after the evidence |

**Extended form** (for hypotheses $A_1,\dots,A_k$ that partition the sample space):

$$P(A_i\mid B) = \frac{P(B\mid A_i)P(A_i)}{\sum_{j=1}^{k}P(B\mid A_j)P(A_j)}$$

**Uses in ML:** Naive Bayes classifier, spam filtering, medical diagnosis, Bayesian networks, Bayesian parameter estimation.

---

### 2.7 Expectation

**Definition:** *The expectation (expected value or mean) of a random variable is the probability-weighted average of all its possible values — the long-run average of the variable.*

- Discrete: $E[X] = \sum_x x\,p(x)$
- Continuous: $E[X] = \int x f(x)\,dx$
- Function of X: $E[g(X)] = \sum_x g(x)p(x)$

**Properties**
1. $E[c] = c$ for a constant c
2. $E[aX+b] = aE[X] + b$
3. **Linearity:** $E[X+Y] = E[X] + E[Y]$ (always true)
4. If X and Y are independent, $E[XY] = E[X]E[Y]$

**Variance** (spread around the mean): $\mathrm{Var}(X) = E[(X-\mu)^2] = E[X^2] - (E[X])^2$; **standard deviation** $\sigma = \sqrt{\mathrm{Var}(X)}$. Also $\mathrm{Var}(aX+b) = a^2\mathrm{Var}(X)$.

**Uses in ML:** the loss we minimise is the *expected* error over data; mean and variance describe features and underlie normalisation and Gaussian models.

---

### 2.8 Covariance

**Definition:** *Covariance measures how two random variables vary together — whether they increase and decrease together or in opposite directions.*

$$\mathrm{Cov}(X,Y) = E\big[(X-\mu_X)(Y-\mu_Y)\big]$$

**Interpretation**
- Cov > 0 → X and Y tend to move in the **same** direction (positive relation).
- Cov < 0 → they move in **opposite** directions (negative relation).
- Cov = 0 → no *linear* relationship (uncorrelated).

**Properties:** $\mathrm{Cov}(X,X) = \mathrm{Var}(X)$; $\mathrm{Cov}(X,Y) = \mathrm{Cov}(Y,X)$; $\mathrm{Cov}(aX, bY) = ab\,\mathrm{Cov}(X,Y)$. If X and Y are independent, Cov = 0 — but **Cov = 0 does not imply independence**.

**Correlation coefficient** (scale-free covariance, always between −1 and +1):
$$\rho_{XY} = \frac{\mathrm{Cov}(X,Y)}{\sigma_X\sigma_Y}$$

**Covariance matrix:** for n features, the n × n symmetric matrix $\Sigma$ with $\Sigma_{ij} = \mathrm{Cov}(X_i,X_j)$ — variances on the diagonal, covariances off the diagonal. It is the key input of **PCA** (Unit 10), LDA and Gaussian models.

---

## 3. Mathematical Formulas and Derivations

### 3.1 Key formulas

| Formula | Symbols | Purpose |
|---|---|---|
| $c_{ij} = \sum_k a_{ik}b_{kj}$ | $a_{ik}$, $b_{kj}$ = elements of A, B | Matrix product |
| $\mathbf{a}\cdot\mathbf{b} = \sum a_ib_i = \|\mathbf{a}\|\|\mathbf{b}\|\cos\theta$ | θ = angle between vectors | Similarity / orthogonality |
| $\|\mathbf{x}\|_p = (\sum\lvert x_i\rvert^p)^{1/p}$ | p ≥ 1 | Vector length |
| $P(A\mid B) = P(A\cap B)/P(B)$ | | Conditional probability |
| $P(A\mid B) = P(B\mid A)P(A)/P(B)$ | | Bayes theorem |
| $E[X] = \sum x\,p(x)$ | p(x) = PMF | Mean |
| $\mathrm{Var}(X) = E[X^2]-(E[X])^2$ | | Spread |
| $\mathrm{Cov}(X,Y) = E[XY]-E[X]E[Y]$ | | Joint variation |
| $s_{xy} = \frac{1}{n-1}\sum(x_i-\bar{x})(y_i-\bar{y})$ | n = sample size | Sample covariance |

### 3.2 Derivation of Bayes theorem

From the definition of conditional probability, applied both ways:

$$P(A\cap B) = P(A\mid B)P(B) \quad\text{and}\quad P(A\cap B) = P(B\mid A)P(A)$$

Equating the two right-hand sides:

$$P(A\mid B)P(B) = P(B\mid A)P(A)$$

Dividing by $P(B)$ (with $P(B)>0$):

$$\boxed{P(A\mid B) = \frac{P(B\mid A)P(A)}{P(B)}}$$

Using total probability $P(B) = \sum_j P(B\mid A_j)P(A_j)$ in the denominator gives the extended form.

### 3.3 Derivation: $\mathrm{Var}(X) = E[X^2] - (E[X])^2$

Let $\mu = E[X]$.

$$\mathrm{Var}(X) = E[(X-\mu)^2] = E[X^2 - 2\mu X + \mu^2]$$

By linearity: $= E[X^2] - 2\mu E[X] + \mu^2 = E[X^2] - 2\mu^2 + \mu^2 = E[X^2] - \mu^2$. ∎

### 3.4 Derivation: $\mathrm{Cov}(X,Y) = E[XY] - E[X]E[Y]$

Let $\mu_X = E[X]$, $\mu_Y = E[Y]$.

$$\mathrm{Cov}(X,Y) = E[(X-\mu_X)(Y-\mu_Y)] = E[XY - \mu_YX - \mu_XY + \mu_X\mu_Y]$$
$$= E[XY] - \mu_YE[X] - \mu_XE[Y] + \mu_X\mu_Y = E[XY] - \mu_X\mu_Y. \;∎$$

For independent X, Y: $E[XY]=E[X]E[Y]$, so Cov = 0.

### 3.5 Variance of a sum

$$\mathrm{Var}(X+Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) + 2\,\mathrm{Cov}(X,Y)$$

(Expand $E[((X-\mu_X)+(Y-\mu_Y))^2]$.) If X, Y are independent the covariance term vanishes.

### 3.6 Transpose of a product

$(AB)^T = B^TA^T$. *Check of dimensions:* if A is m × n and B is n × p, then $(AB)^T$ is p × m; $B^T$ is p × n and $A^T$ is n × m, so $B^TA^T$ is p × m. ✔ (Reversal of order is the key point.)

---

## 4. Diagrams and Visual Representations

### 4.1 Scalar, vector, matrix (tensor hierarchy)

```
 Scalar        Vector (n x 1)     Matrix (m x n)            Tensor (3-D)
   5          [ x1 ]              [ a11 a12 a13 ]           stack of matrices
              [ x2 ]              [ a21 a22 a23 ]           (e.g., RGB image:
              [ x3 ]                                          H x W x 3)
  0-D           1-D                    2-D                      3-D+
```

### 4.2 Matrix multiplication – dimension rule

```
    A        x       B        =       C
 (m x n)          (n x p)          (m x p)
        \_______/
     inner dimensions must match (n = n)
     outer dimensions give result size (m x p)
```

### 4.3 Dataset as a matrix

```
              Feature1  Feature2  ...  Featuren
 Sample 1  [   x11       x12     ...    x1n   ]
 Sample 2  [   x21       x22     ...    x2n   ]      X is  m x n
   ...     [   ...       ...     ...    ...   ]
 Sample m  [   xm1       xm2     ...    xmn   ]
```

### 4.4 Unit balls of the L1, L2 and L∞ norms (set where ‖x‖ = 1, in 2-D)

```
       L1 (diamond)        L2 (circle)         L∞ (square)

           /\                 ___               +-------+
          /  \              /     \             |       |
         /    \            |   .   |            |   .   |
         \    /            |       |            |       |
          \  /              \ ___ /             +-------+
           \/
```

### 4.5 Bayes theorem – Venn view

```
  +-----------------------------------+
  |  S                                |
  |     +---------+                   |
  |     |    A  +-+------+            |
  |     |       |A∩B     |            |
  |     +-------+-+  B   |            |
  |             +--------+            |
  +-----------------------------------+
   P(A|B) = P(A∩B) / P(B)   (overlap as a fraction of B)
```

### 4.6 Probability tree for Bayes theorem (disease test)

```mermaid
flowchart LR
    S((Start)) -->|"P(D) = 0.01"| D[Disease]
    S -->|"P(not D) = 0.99"| N[No disease]
    D -->|"P(+|D) = 0.99"| DP["D and Positive: 0.0099"]
    D -->|"P(-|D) = 0.01"| DN["D and Negative: 0.0001"]
    N -->|"P(+|not D) = 0.05"| NP["not D and Positive: 0.0495"]
    N -->|"P(-|not D) = 0.95"| NN["not D and Negative: 0.9405"]
```

### 4.7 Sign of covariance (scatter plots)

```
 Cov > 0 (positive)     Cov ≈ 0 (no linear trend)     Cov < 0 (negative)
   Y |      . .            Y |  .   .  .                Y | .
     |    . .                |    .    .                  |   . .
     |  . .                  |  .   .   .                 |     . .
     | .                     |    .   .                   |       . .
     +--------- X            +--------- X                 +--------- X
```

---

## 5. Solved Examples

### Example 1 – Dot product, norms and angle

**Problem:** For $\mathbf{a} = (2,3,1)$ and $\mathbf{b} = (1,-1,4)$ find $\mathbf{a}\cdot\mathbf{b}$, $\|\mathbf{a}\|_2$, $\|\mathbf{b}\|_2$ and the angle between them.

**Solution:**
- $\mathbf{a}\cdot\mathbf{b} = 2(1) + 3(-1) + 1(4) = 2 - 3 + 4 = 3$
- $\|\mathbf{a}\|_2 = \sqrt{4+9+1} = \sqrt{14} \approx 3.742$
- $\|\mathbf{b}\|_2 = \sqrt{1+1+16} = \sqrt{18} \approx 4.243$
- $\cos\theta = \dfrac{3}{3.742\times4.243} = \dfrac{3}{15.875} \approx 0.189 \Rightarrow \theta \approx 79.1^\circ$

**Result:** the vectors are not orthogonal (dot product ≠ 0) but nearly perpendicular.

### Example 2 – Matrix multiplication, determinant and inverse

**Problem:** $A = \begin{bmatrix}1&2\\3&4\end{bmatrix}$, $B = \begin{bmatrix}2&0\\1&3\end{bmatrix}$. Find AB, BA, det(A) and $A^{-1}$.

**Solution:**

$AB = \begin{bmatrix}1(2)+2(1) & 1(0)+2(3)\\ 3(2)+4(1) & 3(0)+4(3)\end{bmatrix} = \begin{bmatrix}4&6\\10&12\end{bmatrix}$

$BA = \begin{bmatrix}2(1)+0(3) & 2(2)+0(4)\\ 1(1)+3(3) & 1(2)+3(4)\end{bmatrix} = \begin{bmatrix}2&4\\10&14\end{bmatrix}$

So **AB ≠ BA**.

$\det A = (1)(4) - (2)(3) = -2$ (non-zero, so A is invertible).

$A^{-1} = \dfrac{1}{-2}\begin{bmatrix}4&-2\\-3&1\end{bmatrix} = \begin{bmatrix}-2&1\\1.5&-0.5\end{bmatrix}$

*Check:* first row of A times first column of $A^{-1}$ = $1(-2)+2(1.5) = 1$ ✔; first row times second column = $1(1)+2(-0.5) = 0$ ✔.

### Example 3 – Norms

**Problem:** Find the L1, L2 and L∞ norms of $\mathbf{v} = (3,-4,12)$.

**Solution:**
- L1 = 3 + 4 + 12 = **19**
- L2 = $\sqrt{9+16+144} = \sqrt{169} = $ **13**
- L∞ = max(3, 4, 12) = **12**

Note: L∞ ≤ L2 ≤ L1 (12 ≤ 13 ≤ 19).

### Example 4 – Joint, marginal and conditional distribution

**Problem:** The joint PMF of X and Y is given below. Find the marginals, $P(Y=1\mid X=1)$, and check independence.

| | Y = 0 | Y = 1 | P(X) |
|---|---|---|---|
| **X = 0** | 0.2 | 0.3 | 0.5 |
| **X = 1** | 0.1 | 0.4 | 0.5 |
| **P(Y)** | 0.3 | 0.7 | 1.0 |

**Solution:**
- Marginals (row/column sums): P(X=0) = 0.5, P(X=1) = 0.5; P(Y=0) = 0.3, P(Y=1) = 0.7.
- $P(Y=1\mid X=1) = \dfrac{P(X=1,Y=1)}{P(X=1)} = \dfrac{0.4}{0.5} = 0.8$
- Independence test: $P(X=0)P(Y=0) = 0.5\times0.3 = 0.15 \ne 0.2 = P(X=0,Y=0)$. **Not independent.**

### Example 5 – Bayes theorem (medical test)

**Problem:** A disease affects 1% of people. A test is positive for 99% of sick people (sensitivity) and also positive for 5% of healthy people (false positives). A person tests positive. Find the probability that the person actually has the disease.

**Solution:** Let D = disease, + = positive test.
- $P(D) = 0.01$, $P(D^c) = 0.99$, $P(+\mid D) = 0.99$, $P(+\mid D^c) = 0.05$
- $P(+) = P(+\mid D)P(D) + P(+\mid D^c)P(D^c) = 0.99(0.01) + 0.05(0.99) = 0.0099 + 0.0495 = 0.0594$
- $P(D\mid +) = \dfrac{0.0099}{0.0594} = 0.1667$

**Result:** only about **16.7%**, even though the test is "99% accurate", because the disease is rare (low prior). This is why the prior matters.

### Example 6 – Bayes theorem (three machines)

**Problem:** Machines A, B, C produce 50%, 30%, 20% of items with defect rates 1%, 2%, 3%. An item is found defective. Find the probability that it came from each machine.

**Solution:**
- $P(D) = 0.5(0.01) + 0.3(0.02) + 0.2(0.03) = 0.005 + 0.006 + 0.006 = 0.017$
- $P(A\mid D) = 0.005/0.017 = 0.294$
- $P(B\mid D) = 0.006/0.017 = 0.353$
- $P(C\mid D) = 0.006/0.017 = 0.353$

The three posteriors sum to 1 ✔. Machine C makes only 20% of items but is as likely a source as B.

### Example 7 – Expectation and variance

**Problem:** For a fair six-sided die find E[X] and Var(X).

**Solution:**
- $E[X] = \frac{1}{6}(1+2+3+4+5+6) = \frac{21}{6} = 3.5$
- $E[X^2] = \frac{1}{6}(1+4+9+16+25+36) = \frac{91}{6} = 15.167$
- $\mathrm{Var}(X) = 15.167 - 3.5^2 = 15.167 - 12.25 = 2.917$ ($=35/12$); $\sigma \approx 1.708$.

### Example 8 – Covariance and correlation

**Problem:** X = (2, 4, 6) and Y = (1, 3, 8). Find the covariance and correlation.

**Solution:** $\bar{x} = 4$, $\bar{y} = 4$.

| i | $x_i-\bar{x}$ | $y_i-\bar{y}$ | Product | $(x_i-\bar{x})^2$ | $(y_i-\bar{y})^2$ |
|---|---|---|---|---|---|
| 1 | −2 | −3 | 6 | 4 | 9 |
| 2 | 0 | −1 | 0 | 0 | 1 |
| 3 | 2 | 4 | 8 | 4 | 16 |
| **Sum** | | | **14** | **8** | **26** |

- Sample covariance = 14/(3−1) = **7** (population covariance = 14/3 = 4.667)
- Correlation $\rho = \dfrac{14}{\sqrt{8\times26}} = \dfrac{14}{14.42} \approx$ **0.971**

**Result:** strong positive linear relationship. (The (n−1) factors cancel in ρ, so ρ is the same for sample or population.)

---

## 6. Algorithms and Python Implementation

### 6.1 Matrix multiplication algorithm (pseudocode)

```
Input : A (m x n), B (n x p)
Output: C (m x p)
for i = 1 to m
    for j = 1 to p
        C[i][j] = 0
        for k = 1 to n
            C[i][j] = C[i][j] + A[i][k] * B[k][j]
return C
```

**Dry run** (A, B from Example 2): C[1][1] = 1·2 + 2·1 = 4; C[1][2] = 1·0 + 2·3 = 6; C[2][1] = 3·2 + 4·1 = 10; C[2][2] = 3·0 + 4·3 = 12 → C = [[4, 6], [10, 12]].

**Complexity:** time **O(m·n·p)** (O(n³) for square matrices); space O(m·p) for the result.

### 6.2 Bayes posterior computation (steps)

```
1. Write priors P(Ai) and likelihoods P(B|Ai)
2. Compute joint terms  P(B|Ai) * P(Ai) for every i
3. Evidence P(B) = sum of all joint terms
4. Posterior P(Ai|B) = joint term / P(B)
```

### 6.3 Python (NumPy) – verifying the examples

```python
import numpy as np

# Vectors and norms
a = np.array([2, 3, 1]);  b = np.array([1, -1, 4])
print(np.dot(a, b))                         # dot product
print(np.linalg.norm(a), np.linalg.norm(b)) # L2 norms
v = np.array([3, -4, 12])
print(np.linalg.norm(v, 1), np.linalg.norm(v, 2), np.linalg.norm(v, np.inf))

# Matrix operations
A = np.array([[1, 2], [3, 4]]);  B = np.array([[2, 0], [1, 3]])
print(A @ B)                  # matrix product
print(np.linalg.det(A))       # determinant (about -2)
print(np.linalg.inv(A))       # inverse

# Bayes theorem
prior, sens, fpr = 0.01, 0.99, 0.05
posterior = sens * prior / (sens * prior + fpr * (1 - prior))
print(posterior)              # about 0.1667

# Expectation, variance, covariance, correlation
x = np.array([2, 4, 6]);  y = np.array([1, 3, 8])
print(x.mean(), x.var(ddof=1))              # mean, sample variance
print(np.cov(x, y))                         # covariance matrix (sample)
print(np.corrcoef(x, y)[0, 1])              # correlation, about 0.971
```

---

## 7. Comparison Tables

### 7.1 Scalar vs Vector vs Matrix

| Basis | Scalar | Vector | Matrix |
|---|---|---|---|
| Dimension | 0-D | 1-D | 2-D |
| Description | Single number | Ordered list of numbers | Rectangular array |
| Notation | *a* | **x** | A |
| ML example | Learning rate | One data sample | Whole dataset / weights |

### 7.2 L1 vs L2 vs L∞ norm

| Basis | L1 | L2 | L∞ |
|---|---|---|---|
| Formula | Σ\|xᵢ\| | √Σxᵢ² | max\|xᵢ\| |
| Unit ball (2-D) | Diamond | Circle | Square |
| Distance name | Manhattan | Euclidean | Chebyshev |
| Regularisation | Lasso (sparse weights) | Ridge (small weights) | Rarely used |

### 7.3 Joint vs Marginal vs Conditional probability

| Type | Notation | Meaning |
|---|---|---|
| Joint | P(X, Y) | X and Y occur together |
| Marginal | P(X) | X alone, Y summed out |
| Conditional | P(Y\|X) | Y given X has occurred |

### 7.4 Covariance vs Correlation

| Basis | Covariance | Correlation |
|---|---|---|
| Formula | E[(X−μX)(Y−μY)] | Cov(X,Y)/(σXσY) |
| Range | −∞ to +∞ | −1 to +1 |
| Units | Product of units of X and Y | Unit-less |
| Scale dependent | Yes | No |
| Use | Covariance matrix (PCA) | Comparing strength of relationships |

### 7.5 Independent vs Uncorrelated

| Independent | Uncorrelated |
|---|---|
| P(X,Y) = P(X)P(Y) | Cov(X,Y) = 0 |
| Implies Cov = 0 | Does **not** imply independence |
| Rules out *any* relationship | Rules out only *linear* relationship |

### 7.6 Prior vs Likelihood vs Posterior

| Term | Meaning | When known |
|---|---|---|
| Prior P(H) | Initial belief about hypothesis | Before data |
| Likelihood P(D\|H) | How well H explains the data | From model |
| Posterior P(H\|D) | Updated belief | After data |

---

## 8. Exam Questions and Answers

### 2-Mark Questions

**Q1. Define scalar, vector and matrix.**
A scalar is a single number; a vector is an ordered one-dimensional list of numbers; a matrix is a two-dimensional rectangular array of numbers arranged in rows and columns.

**Q2. When can two matrices be multiplied?**
A (m × n) and B (p × q) can be multiplied only if n = p (columns of A = rows of B). The result is m × q.

**Q3. What is the transpose of a matrix?**
The matrix obtained by interchanging rows and columns, $(A^T)_{ij} = a_{ji}$. Also $(AB)^T = B^TA^T$.

**Q4. What is a norm? Give the L2 norm formula.**
A norm assigns a non-negative length to a vector. $\|\mathbf{x}\|_2 = \sqrt{x_1^2 + \dots + x_n^2}$.

**Q5. State Bayes theorem.**
$P(A\mid B) = \dfrac{P(B\mid A)P(A)}{P(B)}$ — it gives the posterior probability of A after observing evidence B.

**Q6. Define conditional probability.**
$P(A\mid B) = P(A\cap B)/P(B)$, the probability of A given that B has already occurred.

**Q7. Define expectation.**
The probability-weighted average of all values of a random variable: $E[X] = \sum x\,p(x)$.

**Q8. What does a negative covariance indicate?**
When one variable increases the other tends to decrease (inverse linear relationship).

**Q9. When is a matrix singular?**
When its determinant is zero; such a matrix has no inverse.

---

### 5-Mark Questions

**Q1. Explain the different matrix operations with examples.**
*Answer:* Define each of addition, scalar multiplication, transpose, multiplication (with the dimension rule and diagram 4.2), determinant and inverse (2 × 2 formulas), trace. Include one worked example such as Example 2 (AB ≠ BA) to show non-commutativity. End with ML usage: $\hat{y} = X\mathbf{w}$.

**Q2. Explain L1, L2 and L∞ norms with formulas, examples and uses.**
*Answer:* Give the properties of a norm (3 points), a table of formulas, the numerical example v = (3, −4, 12) giving 19, 13, 12 (Example 3), the unit-ball diagram (4.4), and the use in regularisation (Lasso uses L1, Ridge uses L2) and distance calculation.

**Q3. State and prove Bayes theorem. Mention its importance in ML.**
*Answer:* State the theorem and name each term (prior, likelihood, evidence, posterior). Give the derivation in Section 3.2 (equate the two expressions for P(A∩B)). Mention the extended form and its use in Naive Bayes and Bayesian networks.

**Q4. Define joint, marginal and conditional distributions with an example.**
*Answer:* Define each (Section 2.5); use the table of Example 4 to show marginals as row/column sums, a conditional value P(Y=1|X=1) = 0.8, and the independence test.

**Q5. Define covariance. How is it related to correlation? Explain with a covariance matrix.**
*Answer:* Give the definition and interpretation of sign (diagram 4.7), the shortcut formula E[XY] − E[X]E[Y], the correlation formula (range −1 to 1), and the covariance matrix (variances on the diagonal, symmetric). Mention use in PCA.

---

### 10-Mark Questions

**Q1. Explain the basic concepts of linear algebra used in Machine Learning: scalars, vectors, matrices, matrix operations and norms. Give suitable examples.**

*Answer outline:*
1. **Definitions + diagram** of scalar, vector, matrix, tensor (4.1); dataset as an m × n matrix (4.3).
2. **Special matrices** table (identity, diagonal, symmetric, orthogonal).
3. **Operations:** addition, transpose, multiplication (rule + diagram 4.2), dot product, determinant, inverse, trace.
4. **Numerical example:** Example 2 (AB, BA, det, inverse).
5. **Norms:** L1, L2, L∞ formulas, unit balls, Example 3.
6. **ML relevance:** linear regression $X\mathbf{w}$, neural-network layers, regularisation.

**Q2. State Bayes theorem and derive it. A factory has three machines A, B, C producing 50%, 30% and 20% of the output with 1%, 2% and 3% defective items. An item is found defective; find the probability that it was produced by each machine.**

*Answer:* State the theorem and derive it (3.2) → write the extended form → solve as in Example 6:
P(D) = 0.017; P(A|D) = 0.294, P(B|D) = 0.353, P(C|D) = 0.353. Conclude with the check that the posteriors sum to 1 and mention applications in Naive Bayes.

**Q3. Define expectation, variance and covariance. Derive Var(X) = E[X²] − (E[X])² and Cov(X,Y) = E[XY] − E[X]E[Y]. Compute the covariance and correlation of X = (2, 4, 6) and Y = (1, 3, 8).**

*Answer:* Definitions and properties (Sections 2.7–2.8) → derivations 3.3 and 3.4 → numerical solution from Example 8 (covariance 7 (sample), correlation 0.971) → interpretation: strong positive linear relationship → mention covariance matrix and PCA.

---

### Numerical Questions

**N1.** Let $A = \begin{bmatrix}2&1\\0&3\end{bmatrix}$ and $B = \begin{bmatrix}1&4\\2&0\end{bmatrix}$. Find AB, det(A) and tr(A).

*Solution:*
$AB = \begin{bmatrix}2(1)+1(2) & 2(4)+1(0)\\ 0(1)+3(2) & 0(4)+3(0)\end{bmatrix} = \begin{bmatrix}4&8\\6&0\end{bmatrix}$; $\det A = 2(3) - 1(0) = 6$; $\mathrm{tr}(A) = 2+3 = 5$.

**N2.** 40% of emails are spam. The word "offer" appears in 50% of spam emails and 10% of non-spam emails. An email contains "offer". Find the probability that it is spam.

*Solution:* $P(\text{offer}) = 0.5(0.4) + 0.1(0.6) = 0.20 + 0.06 = 0.26$; $P(\text{spam}\mid\text{offer}) = 0.20/0.26 = \mathbf{0.769}$.

**N3.** For X = (1, 2, 3, 4) and Y = (2, 4, 5, 9) find the sample covariance.

*Solution:* $\bar{x} = 2.5$, $\bar{y} = 5$. Deviations of X: −1.5, −0.5, 0.5, 1.5; of Y: −3, −1, 0, 4. Products: 4.5, 0.5, 0, 6 → sum = 11. Sample covariance = 11/(4−1) = **3.667** (positive relationship).

**N4.** A random variable X takes values 1, 2, 3 with probabilities 0.2, 0.5, 0.3. Find E[X] and Var(X).

*Solution:* $E[X] = 0.2 + 1.0 + 0.9 = 2.1$; $E[X^2] = 0.2(1) + 0.5(4) + 0.3(9) = 0.2+2+2.7 = 4.9$; $\mathrm{Var}(X) = 4.9 - 2.1^2 = 4.9 - 4.41 = \mathbf{0.49}$.

**N5.** Find the Frobenius norm of $A = \begin{bmatrix}1&2\\3&4\end{bmatrix}$.

*Solution:* $\|A\|_F = \sqrt{1+4+9+16} = \sqrt{30} \approx \mathbf{5.477}$.

---

## 9. Unit Revision

### Important definitions

- **Scalar / Vector / Matrix:** 0-D / 1-D / 2-D arrays of numbers.
- **Norm:** a non-negative measure of vector length.
- **Probability:** likelihood of an event, between 0 and 1.
- **Joint distribution:** probability of values of X and Y occurring together.
- **Bayes theorem:** posterior = likelihood × prior / evidence.
- **Expectation:** probability-weighted average.
- **Covariance:** measure of joint linear variation of two variables.

### Important formulas

- $c_{ij} = \sum_k a_{ik}b_{kj}$; $(AB)^T = B^TA^T$; $\det\begin{bmatrix}a&b\\c&d\end{bmatrix} = ad-bc$
- L1 = Σ|xᵢ|; L2 = √Σxᵢ²; L∞ = max|xᵢ|
- $P(A\mid B) = P(A\cap B)/P(B)$; $P(A\mid B) = P(B\mid A)P(A)/P(B)$
- $E[X] = \sum x\,p(x)$; $\mathrm{Var}(X) = E[X^2]-(E[X])^2$
- $\mathrm{Cov}(X,Y) = E[XY]-E[X]E[Y]$; $\rho = \mathrm{Cov}/(\sigma_X\sigma_Y)$

### Important diagrams

Matrix multiplication dimension rule; unit balls of norms; Bayes probability tree; Venn diagram for conditional probability; covariance sign scatter plots.

### Important algorithms

Matrix multiplication (O(mnp)); Bayes posterior steps.

### Quick revision points

- Matrix multiplication is **not commutative**; the inner dimensions must match.
- Inverse exists only if det ≠ 0.
- L1 gives sparsity (Lasso); L2 shrinks weights (Ridge).
- Marginals = row/column sums of the joint table.
- Posterior depends strongly on the prior (rare disease → low posterior even with an accurate test).
- Independent ⇒ Cov = 0, but Cov = 0 ⇏ independent.
- The covariance matrix is symmetric with variances on the diagonal.

### Common mistakes to avoid

- Multiplying matrices element-wise instead of row × column.
- Writing $(AB)^T = A^TB^T$ (correct: $B^TA^T$).
- Forgetting to compute the denominator P(B) with total probability in Bayes problems.
- Confusing P(A|B) with P(B|A).
- Using n instead of n − 1 for sample covariance without stating which one is used.
- Forgetting to subtract the means when computing covariance.

---

## 10. Final Syllabus Checklist

| # | Syllabus Topic | Covered |
|---|---|---|
| 1 | Scalar, Vector, Matrix | ✅ (2.1) |
| 2 | Matrix Operations | ✅ (2.2) |
| 3 | Norms | ✅ (2.3) |
| 4 | Probability | ✅ (2.4) |
| 5 | Joint Distribution | ✅ (2.5) |
| 6 | Bayes Theorem | ✅ (2.6) |
| 7 | Expectation | ✅ (2.7) |
| 8 | Covariance | ✅ (2.8) |

**All topics of Unit 2 are covered.**
