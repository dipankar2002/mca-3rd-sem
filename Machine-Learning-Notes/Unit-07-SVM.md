# Unit 7 – Support Vector Machines

> **Syllabus:** Maximum Margin Linear Separators · Quadratic Programming for Maximum Margin Separators · Kernels for Learning Non-linear Functions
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

A **Support Vector Machine (SVM)** is a supervised learning algorithm (mainly for classification) that finds the **best separating hyperplane** between two classes — the one with the **largest margin** (gap) to the nearest training points. Only those nearest points, called **support vectors**, determine the boundary.

**Importance:** SVMs give strong generalisation, have a **single global optimum** (training is a convex optimisation problem, unlike neural networks in Unit 6), work in high-dimensional spaces, and — through the **kernel trick** — can learn **non-linear** boundaries. They connect to earlier units: linear classifiers (Unit 3), norms (Unit 2) and perceptron-like separators (Unit 6).

**Overview of topics**

| Topic | One-line summary |
|---|---|
| Maximum margin linear separators | Among all separating hyperplanes, choose the one with the widest margin |
| Quadratic programming | Maximising the margin is a convex QP, solved through its dual |
| Kernels | Replace dot products by kernel functions to learn non-linear boundaries |

---

## 2. Detailed Theory

### 2.1 Maximum Margin Linear Separators

**Linear separator (recap):** for training data $(\mathbf{x}_i,y_i)$ with labels $y_i\in\{+1,-1\}$, a hyperplane $\mathbf{w}\cdot\mathbf{x}+b=0$ classifies a point by $\operatorname{sign}(\mathbf{w}\cdot\mathbf{x}+b)$. The data is **linearly separable** if some hyperplane gives $y_i(\mathbf{w}\cdot\mathbf{x}_i+b)>0$ for all i.

**Problem:** for separable data there are **infinitely many** separating hyperplanes (a perceptron may return any of them, Unit 6). Which is best?

**Margin – definition:** *The margin is the distance between the separating hyperplane and the closest training points of either class.* The **maximum margin separator** is the hyperplane with the largest margin. A wide margin means the classifier is **robust to noise** and is expected to **generalise better** to unseen data (supported by statistical learning theory — structural risk minimisation; larger margin ⇒ lower capacity ⇒ lower risk of overfitting).

**Key terms**

| Term | Meaning |
|---|---|
| Hyperplane | $\mathbf{w}\cdot\mathbf{x}+b=0$; $\mathbf{w}$ is perpendicular to it |
| Functional margin | $y_i(\mathbf{w}\cdot\mathbf{x}_i+b)$ — positive if correctly classified; depends on the scale of w |
| Geometric margin | $\dfrac{y_i(\mathbf{w}\cdot\mathbf{x}_i+b)}{\lVert\mathbf{w}\rVert}$ — the actual distance of the point from the hyperplane |
| Margin boundaries | The two parallel hyperplanes $\mathbf{w}\cdot\mathbf{x}+b=+1$ and $=-1$ |
| **Support vectors** | Training points lying **exactly on the margin boundaries**; they alone fix the solution |
| Margin width | $\dfrac{2}{\lVert\mathbf{w}\rVert}$ |

**Canonical form:** since $(\mathbf{w},b)$ can be rescaled freely, we scale them so that the closest points satisfy $y_i(\mathbf{w}\cdot\mathbf{x}_i+b)=1$. Then every point obeys

$$y_i(\mathbf{w}\cdot\mathbf{x}_i+b)\ge1,$$

the distance of each class's closest point from the hyperplane is $1/\lVert\mathbf{w}\rVert$, and the **margin width is $2/\lVert\mathbf{w}\rVert$**. Maximising the margin ⇔ **minimising $\lVert\mathbf{w}\rVert$** (derivation: Section 3.1).

**Properties of the SVM solution**
- The hyperplane depends **only on the support vectors**; deleting any other point does not change it.
- The maximum-margin hyperplane is **unique**.
- Prediction needs only the support vectors, so the model is compact.

**Soft margin SVM (non-separable or noisy data):** real data usually overlaps, or a single outlier would shrink the margin. Allow some violations using **slack variables** $\xi_i\ge0$:

$$y_i(\mathbf{w}\cdot\mathbf{x}_i+b)\ge1-\xi_i$$

- $\xi_i=0$: correct and outside/on the margin; $0<\xi_i\le1$: inside the margin but correctly classified; $\xi_i>1$: **misclassified**.
- Objective: $\min\ \tfrac12\lVert\mathbf{w}\rVert^2+C\sum_i\xi_i$.
- **C** is the regularisation (penalty) parameter: **large C** → few violations, narrow margin, risk of **overfitting**; **small C** → wider margin, more violations tolerated, risk of **underfitting**.
- Equivalent **hinge-loss** view: $\xi_i=\max(0,\,1-y_if(\mathbf{x}_i))$ (Section 3.5).

**Hard margin** = soft margin with $C\to\infty$ (no violations; requires separable data and is sensitive to outliers).

---

### 2.2 Quadratic Programming for Maximum Margin Separators

**Quadratic programming (QP):** *an optimisation problem with a quadratic objective function and linear constraints.* If the objective is convex (as here), the problem has **one global minimum** and no local minima — a big advantage over neural networks.

**Primal problem (hard margin):**

$$\min_{\mathbf{w},b}\ \tfrac12\lVert\mathbf{w}\rVert^2\qquad\text{subject to}\qquad y_i(\mathbf{w}\cdot\mathbf{x}_i+b)\ge1,\ \ i=1,\dots,n$$

(The factor ½ is for convenience; the objective is quadratic in $\mathbf{w}$, the constraints are linear.)

**Solving via the Lagrangian dual:** introduce a Lagrange multiplier $\alpha_i\ge0$ for each constraint:

$$L(\mathbf{w},b,\boldsymbol\alpha)=\tfrac12\lVert\mathbf{w}\rVert^2-\sum_i\alpha_i\big[y_i(\mathbf{w}\cdot\mathbf{x}_i+b)-1\big]$$

Setting $\partial L/\partial\mathbf{w}=0$ and $\partial L/\partial b=0$ gives

$$\mathbf{w}=\sum_i\alpha_iy_i\mathbf{x}_i,\qquad\sum_i\alpha_iy_i=0$$

Substituting back gives the **dual problem**:

$$\max_{\boldsymbol\alpha}\ \sum_i\alpha_i-\frac12\sum_i\sum_j\alpha_i\alpha_jy_iy_j\,(\mathbf{x}_i\cdot\mathbf{x}_j)\quad\text{subject to}\quad\alpha_i\ge0,\ \ \sum_i\alpha_iy_i=0$$

This is again a convex QP, now in the variables $\alpha_i$ (one per training point).

**KKT (complementary slackness) condition:** $\alpha_i\,[\,y_i(\mathbf{w}\cdot\mathbf{x}_i+b)-1\,]=0$. Therefore:
- $\alpha_i=0$ for points **strictly outside** the margin (they do not affect the solution);
- $\alpha_i>0$ **only for support vectors** (points exactly on the margin, where $y_i(\mathbf{w}\cdot\mathbf{x}_i+b)=1$).

**Decision function:** using only support vectors (SV):

$$f(\mathbf{x})=\operatorname{sign}\Big(\sum_{i\in SV}\alpha_iy_i\,(\mathbf{x}_i\cdot\mathbf{x})+b\Big),\qquad b=y_s-\sum_{i\in SV}\alpha_iy_i\,(\mathbf{x}_i\cdot\mathbf{x}_s)\ \ \text{for any support vector }s$$

**Why the dual is important**
1. The data enter **only through dot products** $\mathbf{x}_i\cdot\mathbf{x}_j$ → they can be replaced by **kernels** (Section 2.3).
2. The constraints become simple (bounds and one equality).
3. Sparse solution: most $\alpha_i=0$.

**Soft-margin dual:** identical, except the constraint becomes **$0\le\alpha_i\le C$** (Section 3.3). Point types: $\alpha_i=0$ → outside the margin; $0<\alpha_i<C$ → exactly on the margin; $\alpha_i=C$ → inside the margin or misclassified.

**Solving the QP in practice:** general QP solvers, or specialised algorithms such as **SMO (Sequential Minimal Optimisation)**, which repeatedly optimises two multipliers at a time. Training cost is roughly between O(n²) and O(n³) in the number of samples n, so SVMs are best for small/medium datasets; prediction costs O(#SV × d).

---

### 2.3 Kernels for Learning Non-linear Functions

**Problem:** many datasets are not linearly separable in the original space (e.g., one class surrounds the other).

**Idea:** map the inputs by a function $\varphi:\mathbb{R}^d\to\mathcal{F}$ into a **higher-dimensional feature space** where the data become (nearly) linearly separable, and learn a maximum-margin **linear** separator there. Its image in the original space is a **non-linear** boundary. (Cover's theorem: data are more likely to be separable in a higher dimension.)

**The kernel trick:** computing $\varphi(\mathbf{x})$ explicitly may be very expensive (or infinite-dimensional). But the dual and the decision function need only **dot products** in feature space. A **kernel function** computes this dot product **directly from the original vectors**:

$$K(\mathbf{x},\mathbf{z})=\varphi(\mathbf{x})\cdot\varphi(\mathbf{z})$$

So just replace every $\mathbf{x}_i\cdot\mathbf{x}_j$ by $K(\mathbf{x}_i,\mathbf{x}_j)$:

$$\max_{\boldsymbol\alpha}\sum_i\alpha_i-\tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_jK(\mathbf{x}_i,\mathbf{x}_j),\qquad f(\mathbf{x})=\operatorname{sign}\Big(\sum_{i\in SV}\alpha_iy_iK(\mathbf{x}_i,\mathbf{x})+b\Big)$$

**Example of the trick:** for 2-D inputs the kernel $K(\mathbf{x},\mathbf{z})=(\mathbf{x}\cdot\mathbf{z})^2$ equals the dot product of $\varphi(\mathbf{x})=(x_1^2,\ \sqrt2\,x_1x_2,\ x_2^2)$ — but we never have to build that 3-D vector (Example 4).

**Common kernels**

| Kernel | Formula | Remarks |
|---|---|---|
| Linear | $K=\mathbf{x}\cdot\mathbf{z}$ | No mapping; ordinary linear SVM |
| Polynomial | $K=(\mathbf{x}\cdot\mathbf{z}+c)^d$ | Degree d; captures feature interactions |
| RBF (Gaussian) | $K=\exp(-\gamma\lVert\mathbf{x}-\mathbf{z}\rVert^2)$, $\gamma>0$ | Most popular; **infinite-dimensional** feature space; value 1 for identical points, → 0 for distant points |
| Sigmoid | $K=\tanh(\kappa\,\mathbf{x}\cdot\mathbf{z}+c)$ | Resembles a two-layer neural network; not always a valid kernel |

**Valid kernel – Mercer's condition:** $K$ must be **symmetric and positive semi-definite**: for any set of points, the **Gram matrix** $G_{ij}=K(\mathbf{x}_i,\mathbf{x}_j)$ must be symmetric with non-negative eigenvalues. Then a feature map $\varphi$ is guaranteed to exist. New kernels can be built from valid ones by sums, products and positive scaling.

**Hyper-parameters:** $C$ (penalty), kernel parameters ($\gamma$ for RBF, d for polynomial). **RBF γ:** large γ → very narrow bumps around each point → complex boundary and **overfitting**; small γ → smooth, almost linear boundary → **underfitting**. They are chosen by **cross-validation / grid search**.

**Practical points:** scale (standardise) the features before using an SVM, especially with RBF; for more than two classes use **One-vs-Rest** or **One-vs-One** combinations of binary SVMs.

**Advantages of SVMs:** effective in high dimensions; global optimum (convex); memory-efficient (only support vectors stored); flexible through kernels; good generalisation. **Disadvantages:** slow on very large datasets; sensitive to the choice of kernel, C and γ; needs feature scaling; no direct probability output; hard to interpret with non-linear kernels.

**Applications:** text and document classification, image classification and face detection, bioinformatics (gene/protein classification), handwriting recognition.

---

## 3. Mathematical Formulas and Derivations

### 3.1 Margin width and the optimisation objective

**Distance of a point** $\mathbf{x}$ from the hyperplane $\mathbf{w}\cdot\mathbf{x}+b=0$ is $\dfrac{\lvert\mathbf{w}\cdot\mathbf{x}+b\rvert}{\lVert\mathbf{w}\rVert}$ (as $\mathbf{w}$ is the normal vector).

**Distance between the margin planes** $\mathbf{w}\cdot\mathbf{x}+b=+1$ and $\mathbf{w}\cdot\mathbf{x}+b=-1$: take a point $\mathbf{x}_-$ on the lower plane and move along the normal to the upper plane, $\mathbf{x}_+=\mathbf{x}_-+\lambda\mathbf{w}$. Then

$$\mathbf{w}\cdot(\mathbf{x}_-+\lambda\mathbf{w})+b=1\ \Rightarrow\ (\mathbf{w}\cdot\mathbf{x}_-+b)+\lambda\lVert\mathbf{w}\rVert^2=1\ \Rightarrow\ -1+\lambda\lVert\mathbf{w}\rVert^2=1\ \Rightarrow\ \lambda=\frac{2}{\lVert\mathbf{w}\rVert^2}$$

$$\text{margin width}=\lVert\lambda\mathbf{w}\rVert=\lambda\lVert\mathbf{w}\rVert=\frac{2}{\lVert\mathbf{w}\rVert}$$

Maximising $2/\lVert\mathbf{w}\rVert$ is equivalent to **minimising $\lVert\mathbf{w}\rVert$**, i.e., minimising $\tfrac12\lVert\mathbf{w}\rVert^2$ (smooth and convex) subject to $y_i(\mathbf{w}\cdot\mathbf{x}_i+b)\ge1$. ∎

### 3.2 Derivation of the dual problem

Start from $L=\tfrac12\lVert\mathbf{w}\rVert^2-\sum_i\alpha_i[y_i(\mathbf{w}\cdot\mathbf{x}_i+b)-1]$.

1. $\dfrac{\partial L}{\partial\mathbf{w}}=\mathbf{w}-\sum_i\alpha_iy_i\mathbf{x}_i=0\ \Rightarrow\ \mathbf{w}=\sum_i\alpha_iy_i\mathbf{x}_i$
2. $\dfrac{\partial L}{\partial b}=-\sum_i\alpha_iy_i=0\ \Rightarrow\ \sum_i\alpha_iy_i=0$
3. Substitute (1) into $L$. Since $\lVert\mathbf{w}\rVert^2=\sum_{i,j}\alpha_i\alpha_jy_iy_j\,\mathbf{x}_i\cdot\mathbf{x}_j$ and $\sum_i\alpha_iy_i\,\mathbf{w}\cdot\mathbf{x}_i=\sum_{i,j}\alpha_i\alpha_jy_iy_j\,\mathbf{x}_i\cdot\mathbf{x}_j$:

$$L=\tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\,\mathbf{x}_i\!\cdot\!\mathbf{x}_j-\sum_{i,j}\alpha_i\alpha_jy_iy_j\,\mathbf{x}_i\!\cdot\!\mathbf{x}_j-b\underbrace{\sum_i\alpha_iy_i}_{=0}+\sum_i\alpha_i$$

$$\boxed{L_D(\boldsymbol\alpha)=\sum_i\alpha_i-\frac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\,(\mathbf{x}_i\cdot\mathbf{x}_j)}\quad\text{maximised subject to }\alpha_i\ge0,\ \sum_i\alpha_iy_i=0\ \ ∎$$

(Because the primal is convex, the maximum of the dual equals the minimum of the primal — strong duality; see Example 2, where both equal 0.25.)

### 3.3 Soft-margin dual – why $0\le\alpha_i\le C$

Lagrangian: $L=\tfrac12\lVert\mathbf{w}\rVert^2+C\sum\xi_i-\sum\alpha_i[y_i(\mathbf{w}\cdot\mathbf{x}_i+b)-1+\xi_i]-\sum\mu_i\xi_i$ with $\alpha_i,\mu_i\ge0$. Setting $\partial L/\partial\xi_i=0$ gives $C-\alpha_i-\mu_i=0$; since $\mu_i\ge0$, we get $\alpha_i\le C$. The rest of the derivation is the same as in 3.2, so the dual objective is unchanged but with the **box constraint $0\le\alpha_i\le C$**. ∎

### 3.4 Kernel trick – polynomial example

For $\mathbf{x}=(x_1,x_2)$, $\mathbf{z}=(z_1,z_2)$:

$$(\mathbf{x}\cdot\mathbf{z})^2=(x_1z_1+x_2z_2)^2=x_1^2z_1^2+2x_1x_2z_1z_2+x_2^2z_2^2=\varphi(\mathbf{x})\cdot\varphi(\mathbf{z}),\quad\varphi(\mathbf{x})=(x_1^2,\sqrt2x_1x_2,x_2^2)$$

Cost: the kernel needs one dot product (d multiplications) and a square, whereas explicit mapping to a degree-d polynomial space needs about $\binom{d+p-1}{d}$ features for p inputs. ∎

### 3.5 Hinge-loss formulation

For $f(\mathbf{x})=\mathbf{w}\cdot\mathbf{x}+b$, the optimal slack is $\xi_i=\max(0,1-y_if(\mathbf{x}_i))$ — the **hinge loss**. The soft-margin SVM is therefore

$$\min_{\mathbf{w},b}\ \tfrac12\lVert\mathbf{w}\rVert^2+C\sum_i\max\big(0,\,1-y_if(\mathbf{x}_i)\big)$$

i.e., an L2-regularised linear classifier trained with the hinge loss (compare log-loss in logistic regression, Unit 3).

### 3.6 Key formulas summary

| Formula | Purpose |
|---|---|
| $\mathbf{w}\cdot\mathbf{x}+b=0$ | Separating hyperplane |
| $y_i(\mathbf{w}\cdot\mathbf{x}_i+b)\ge1$ | Constraint (canonical form) |
| Margin width $=2/\lVert\mathbf{w}\rVert$ | Quantity to maximise |
| $\min\ \tfrac12\lVert\mathbf{w}\rVert^2$ | Hard-margin primal (QP) |
| $\min\ \tfrac12\lVert\mathbf{w}\rVert^2+C\sum\xi_i$ | Soft-margin primal |
| $\mathbf{w}=\sum\alpha_iy_i\mathbf{x}_i$, $\sum\alpha_iy_i=0$ | Stationarity conditions |
| $\max\ \sum\alpha_i-\frac12\sum\alpha_i\alpha_jy_iy_jK_{ij}$ | Dual (with kernel) |
| $0\le\alpha_i\le C$ | Soft-margin constraint |
| $f(\mathbf{x})=\operatorname{sign}(\sum\alpha_iy_iK(\mathbf{x}_i,\mathbf{x})+b)$ | Decision function |
| $K=(\mathbf{x}\cdot\mathbf{z}+c)^d$; $K=e^{-\gamma\lVert\mathbf{x}-\mathbf{z}\rVert^2}$ | Polynomial and RBF kernels |

---

## 4. Diagrams and Visual Representations

### 4.1 Many separating hyperplanes – which is best?

```
  x2 |   o  o                    +  +
     |  o  o   \  \  \         +  +  +       Any of these lines separates the classes,
     |   o  o    \  \  \     +  +            but the one with the widest gap
     |    o        \  \  \                    to both classes generalises best.
     +--------------------------- x1
```

### 4.2 Maximum-margin hyperplane and support vectors

```
  x2 |                         +  +   +
     |   o    o         w.x+b=+1  - - - - - - - - -     <- margin boundary (+)
     |     o      [o]         \           [+]  +        SV = support vector (circled in books)
     |  o       - - - - - - - - -  w.x+b = 0           <- separating hyperplane
     |     o  [o]                 \                       <- SV of class o
     |        w.x+b=-1  - - - - - - - - -               <- margin boundary (-)
     |                   |<------ 2/||w|| ------>|        margin width = 2/||w||
     +------------------------------------------ x1
   Only the points on the dashed margin lines ([o] and [+]) determine the hyperplane.
```

A simpler picture to redraw in the exam:

```
      o      |      +
   o    o    |   +     +
      [o] ---|--- [+]       solid line   : decision boundary  w.x + b = 0
   o    :    |    :  +      dashed lines : w.x + b = -1 and +1
      o :    |    :         [ ] = support vectors
        :<-- margin --->:   margin = 2/||w||
```

### 4.3 Soft margin – slack variables

```
          o  o               + + +
        o     o   [o]  |  [+]   +        points inside the margin or on the wrong side
          o     (o)xi  |       +         get slack  xi > 0
        o        . . . | . . . .
              (+)xi>1  |   (misclassified: xi > 1)
          o            |      +
   Objective: minimise  1/2 ||w||^2 + C * (sum of slacks)
```

### 4.4 From the primal problem to the kernel SVM

```mermaid
flowchart TD
    A[Training data and labels] --> B[Primal: min 1/2 norm w squared with y_i w.x_i + b >= 1]
    B --> C[Lagrangian with multipliers alpha_i >= 0]
    C --> D[Set derivatives to zero: w = sum alpha_i y_i x_i and sum alpha_i y_i = 0]
    D --> E[Dual QP: max sum alpha - 1/2 sum alpha_i alpha_j y_i y_j K x_i x_j]
    E --> F[Solve QP e.g. with SMO]
    F --> G[Support vectors are the points with alpha_i > 0]
    G --> H[Predict: sign of sum alpha_i y_i K x_i x + b]
```

### 4.5 Kernel idea – mapping to a higher dimension (1-D → 2-D)

```
  1-D data: not separable by one point         Map  x -> (x, x^2):  now separable
                                                  x^2
  - -  o  o  o  - -        o = class A           9 |  -(-3)             -(3)
 -3  -2 -1 0 1  2  3      - = class B            4 |.....................  <- line x^2 = 4
        (B . A . B)                              1 |      o(-1)    o(1)
                                                 0 |          o(0)
                                                   +-------------------------- x
```

### 4.6 Effect of the parameter C

```
  Large C                          Small C
  narrow margin                    wide margin
  few violations                   more violations allowed
  complex boundary, may overfit    simpler boundary, may underfit
      o | +                            o  |    +
     o  |  +   (tries to fit           o   | +  (ignores a few outliers,
   o  + | o     every point)              |      larger margin)
```

### 4.7 Effect of RBF parameter γ

```
  small gamma : smooth, almost linear boundary     -> underfitting
  suitable    : boundary follows the class shapes  -> good generalisation
  large gamma : tiny islands around single points  -> overfitting
```

### 4.8 XOR becomes separable with the map (x₁, x₂) → (x₁, x₂, x₁x₂)

```
  Input space (not separable)              Feature space: third coordinate x1*x2
   x2                                       (1,1)  -> x1x2 = +1   class +
  (-1,1) -   + (1,1)                        (-1,-1)-> x1x2 = +1   class +
  (-1,-1)+   - (1,-1)                       (1,-1) -> x1x2 = -1   class -
                                            (-1,1) -> x1x2 = -1   class -
   + and - are diagonal                     The plane x1*x2 = 0 (z3 = 0) separates them
```

---

## 5. Solved Examples

### Example 1 – Classification and distance from a hyperplane

**Problem:** A linear SVM has $\mathbf{w}=(3,4)$ and $b=-10$. Classify the points (4, 2) and (1, 1), find their distances from the hyperplane and the margin width (assuming canonical scaling).

**Solution:** $\lVert\mathbf{w}\rVert=\sqrt{9+16}=5$.
- (4, 2): $f=3(4)+4(2)-10=10>0$ → class **+1**; distance $=10/5=\mathbf{2}$.
- (1, 1): $f=3+4-10=-3<0$ → class **−1**; distance $=3/5=\mathbf{0.6}$.
- Margin width $=2/\lVert\mathbf{w}\rVert=2/5=\mathbf{0.4}$.

### Example 2 – Hard-margin SVM solved through the dual

**Problem:** Positive examples $\mathbf{x}_1=(3,3)$, $\mathbf{x}_2=(4,3)$; negative example $\mathbf{x}_3=(1,1)$. Find the maximum-margin hyperplane.

**Solution:**
1. **Dual objective:** $\sum\alpha_i-\tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\,\mathbf{x}_i\cdot\mathbf{x}_j$ with constraint $\alpha_1+\alpha_2-\alpha_3=0$ (since $y=+1,+1,-1$).
2. Dot products needed: $\mathbf{x}_1\cdot\mathbf{x}_1=18$, $\mathbf{x}_1\cdot\mathbf{x}_3=6$, $\mathbf{x}_3\cdot\mathbf{x}_3=2$.
3. From the geometry, the closest points are $\mathbf{x}_1$ and $\mathbf{x}_3$, so take $\alpha_2=0$ → constraint gives $\alpha_1=\alpha_3=\alpha$. The quadratic term is $\alpha^2[18-2(6)+2]=8\alpha^2$, so
   $$L_D=2\alpha-\tfrac12(8\alpha^2)=2\alpha-4\alpha^2\ \Rightarrow\ \frac{dL_D}{d\alpha}=2-8\alpha=0\ \Rightarrow\ \alpha=\tfrac14$$
   So $\boldsymbol\alpha=(\tfrac14,\,0,\,\tfrac14)$; $L_D=0.5-0.25=0.25$.
4. **Weights:** $\mathbf{w}=\sum\alpha_iy_i\mathbf{x}_i=\tfrac14(3,3)-\tfrac14(1,1)=(0.5,\,0.5)$.
5. **Bias** from support vector $\mathbf{x}_1$: $b=y_1-\mathbf{w}\cdot\mathbf{x}_1=1-3=-2$.
6. **Hyperplane:** $0.5x_1+0.5x_2-2=0$, i.e., $x_1+x_2=4$.

**Checks:**
- $f(\mathbf{x}_1)=3-2=+1$ ✔ (on margin); $f(\mathbf{x}_3)=1-2=-1$ ✔ (on margin); $f(\mathbf{x}_2)=3.5-2=1.5\ge1$ ✔ (outside margin, $\alpha_2=0$).
- Support vectors: **(3, 3) and (1, 1)**.
- $\lVert\mathbf{w}\rVert^2=0.5$, so the primal value $\tfrac12\lVert\mathbf{w}\rVert^2=0.25=L_D$ ✔ (strong duality). Margin width $=2/\sqrt{0.5}=\mathbf{2.828}$.
- $\sum\alpha_iy_i=\tfrac14-\tfrac14=0$ ✔.

**Prediction:** new point (2, 3): $f=0.5(2)+0.5(3)-2=0.5>0$ → **+1**. Point (0, 0): $f=-2$ → **−1**. Distance of $\mathbf{x}_2=(4,3)$ from the boundary $=1.5/\sqrt{0.5}=\mathbf{2.121}$.

**Prediction using the dual form:** $f(2,3)=\tfrac14(3\cdot2+3\cdot3)-\tfrac14(1\cdot2+1\cdot3)+b=3.75-1.25-2=\mathbf{0.5}$ ✔ (same result, using only support vectors).

### Example 3 – Slack variables and the soft-margin objective

**Problem:** For a soft-margin SVM with $\lVert\mathbf{w}\rVert^2=1$ and $C=2$, four points have $(y,\ f(\mathbf{x}))$ = (+1, 2.0), (+1, 0.4), (−1, −0.2), (−1, 0.5). Find the slack of each point and the objective value.

**Solution:** $\xi=\max(0,1-yf)$:

| Point | y·f | ξ | Interpretation |
|---|---|---|---|
| (+1, 2.0) | 2.0 | **0** | outside the margin, correct |
| (+1, 0.4) | 0.4 | **0.6** | inside the margin, correct |
| (−1, −0.2) | 0.2 | **0.8** | inside the margin, correct |
| (−1, 0.5) | −0.5 | **1.5** | **misclassified** (ξ > 1) |

$\sum\xi=2.9$. Objective $=\tfrac12(1)+2(2.9)=0.5+5.8=\mathbf{6.3}$. A larger C would penalise these violations even more and push the solution to a narrower margin.

### Example 4 – The kernel trick (polynomial kernel)

**Problem:** For $\mathbf{x}=(1,2)$, $\mathbf{z}=(3,1)$ compute $K(\mathbf{x},\mathbf{z})=(\mathbf{x}\cdot\mathbf{z})^2$ directly and through the feature map $\varphi(\mathbf{x})=(x_1^2,\sqrt2x_1x_2,x_2^2)$.

**Solution:**
- **Kernel (direct):** $\mathbf{x}\cdot\mathbf{z}=3+2=5\Rightarrow K=5^2=\mathbf{25}$.
- **Explicit map:** $\varphi(\mathbf{x})=(1,\ 2\sqrt2,\ 4)=(1,2.828,4)$; $\varphi(\mathbf{z})=(9,\ 3\sqrt2,\ 1)=(9,4.243,1)$.
  $\varphi(\mathbf{x})\cdot\varphi(\mathbf{z})=9+2.828\times4.243+4=9+12+4=\mathbf{25}$ ✔.
- The same value is obtained without ever computing $\varphi$ — that is the kernel trick. With the inhomogeneous kernel $(\mathbf{x}\cdot\mathbf{z}+1)^2=(5+1)^2=\mathbf{36}$.

### Example 5 – A 1-D problem that becomes separable (non-linear mapping)

**Problem:** Class A (−1): x = −1, 0, 1; Class B (+1): x = −3, 3. Show that a feature map makes them separable.

**Solution:** In 1-D no single threshold separates B (outer) from A (inner). Use $\varphi(x)=(x,x^2)$:
- A → (−1, 1), (0, 0), (1, 1); B → (−3, 9), (3, 9).
- The line $x^2=4$ (decision function $f=x^2-4$) separates them: A gives −3, −4, −3 (negative); B gives +5, +5 (positive).

In the original space this is the non-linear rule "class B if $|x|>2$".

### Example 6 – XOR with a feature map

**Problem:** Show that the XOR points (±1 coding) become linearly separable with $\varphi(x_1,x_2)=(x_1,x_2,x_1x_2)$.

**Solution:** (1, 1) → third coordinate +1 and (−1, −1) → +1 (class +1); (1, −1) → −1 and (−1, 1) → −1 (class −1). The hyperplane $\mathbf{w}=(0,0,1)$, $b=0$ gives $f=x_1x_2=\pm1$, so all four points satisfy $yf=1$ (all are support vectors) and the margin width is $2/\lVert\mathbf{w}\rVert=2$. A single perceptron fails on XOR (Unit 6), but an SVM with a polynomial kernel solves it.

### Example 7 – RBF kernel values

**Problem:** Compute the RBF kernel for γ = 0.5 with $\mathbf{x}=(1,2)$, $\mathbf{z}=(2,0)$; and for γ = 1 with $\mathbf{x}=(0,0)$, $\mathbf{z}=(1,1)$.

**Solution:**
- $\lVert\mathbf{x}-\mathbf{z}\rVert^2=1+4=5$ → $K=e^{-0.5\times5}=e^{-2.5}=\mathbf{0.0821}$.
- $\lVert\mathbf{x}-\mathbf{z}\rVert^2=2$ → $K=e^{-2}=\mathbf{0.1353}$.
- Interpretation: K = 1 for identical points and falls toward 0 as the distance increases; it behaves as a **similarity measure**.

---

## 6. Algorithms and Python Implementation

### 6.1 SVM training and prediction (summary algorithm)

```
Training (soft-margin, kernel K, penalty C)
 1. Standardise the features
 2. Choose kernel K and parameters (C, gamma / degree) by cross-validation
 3. Solve the dual QP (e.g., with SMO):
        maximise  sum(alpha_i) - 1/2 sum_ij alpha_i alpha_j y_i y_j K(x_i, x_j)
        subject to  0 <= alpha_i <= C   and   sum(alpha_i y_i) = 0
 4. Support vectors <- all points with alpha_i > 0
 5. b <- average over margin SVs (0 < alpha_i < C) of  y_s - sum_i alpha_i y_i K(x_i, x_s)

Prediction for a new x:
    f(x) = sum over support vectors of alpha_i y_i K(x_i, x) + b
    class = sign(f(x))
```

**Dry run:** Example 2 (α = (¼, 0, ¼), w = (0.5, 0.5), b = −2, f(2,3) = 0.5 → class +1).
**Complexity:** training about O(n²) to O(n³); prediction O(#SV · d); memory: only the support vectors are stored.

### 6.2 SMO – idea in brief

The dual has the equality constraint $\sum\alpha_iy_i=0$, so the smallest possible update changes **two** multipliers at once. SMO repeatedly: (1) picks two multipliers that violate the KKT conditions, (2) optimises them analytically (a 1-D quadratic), (3) updates b, until all KKT conditions hold. No numerical QP library is needed.

### 6.3 Python – linear SVM on the worked example

```python
import numpy as np
from sklearn.svm import SVC

X = np.array([[3, 3], [4, 3], [1, 1]])
y = np.array([1, 1, -1])

clf = SVC(kernel="linear", C=1e6).fit(X, y)      # very large C ~ hard margin
print(clf.coef_, clf.intercept_)                  # [[0.5 0.5]] [-2.]
print(clf.support_vectors_)                       # (1,1) and (3,3)
print(clf.dual_coef_)                             # alpha_i * y_i = [-0.25  0.25]
print(clf.predict([[2, 3], [0, 0]]))              # [ 1 -1 ]
print("margin width:", 2 / np.linalg.norm(clf.coef_))   # 2.828
```

### 6.4 Python – linear vs RBF kernel on non-linear data

```python
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

X, y = make_circles(n_samples=300, noise=0.1, factor=0.4, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

lin = SVC(kernel="linear").fit(X_tr, y_tr)
rbf = SVC(kernel="rbf", gamma="scale", C=1).fit(X_tr, y_tr)
print("Linear:", lin.score(X_te, y_te))    # about 0.41 (a line cannot separate rings)
print("RBF   :", rbf.score(X_te, y_te))    # about 1.0
```

### 6.5 Python – choosing C and γ by cross-validated grid search

```python
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV

pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
grid = GridSearchCV(pipe,
                    {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.001, 0.01, 0.1, 1]},
                    cv=5).fit(X_tr, y_tr)
print(grid.best_params_, grid.best_score_)
```

### 6.6 Python – kernels from scratch

```python
import numpy as np

def poly_kernel(x, z, c=1, d=2):  return (np.dot(x, z) + c) ** d
def rbf_kernel(x, z, gamma=0.5):  return np.exp(-gamma * np.sum((x - z) ** 2))

x, z = np.array([1, 2]), np.array([3, 1])
print(poly_kernel(x, z, c=0, d=2))                 # 25
print(poly_kernel(x, z, c=1, d=2))                 # 36
print(rbf_kernel(np.array([1, 2]), np.array([2, 0]), gamma=0.5))   # 0.0821
```

*(The outputs shown were checked by running the code; exact scores can differ slightly between scikit-learn versions.)*

---

## 7. Comparison Tables

### 7.1 Hard margin vs Soft margin SVM

| Basis | Hard margin | Soft margin |
|---|---|---|
| Data | Must be linearly separable | Separable or overlapping / noisy |
| Violations | None allowed | Allowed through slack $\xi_i$ |
| Objective | $\min\ \tfrac12\lVert\mathbf{w}\rVert^2$ | $\min\ \tfrac12\lVert\mathbf{w}\rVert^2+C\sum\xi_i$ |
| Dual constraint | $\alpha_i\ge0$ | $0\le\alpha_i\le C$ |
| Outliers | Very sensitive | More robust (controlled by C) |

### 7.2 SVM vs Perceptron

| Basis | Perceptron | SVM |
|---|---|---|
| Solution | Any separating hyperplane | **Maximum-margin** hyperplane |
| Uniqueness | Depends on initialisation / order | Unique global optimum |
| Training | Error-driven updates | Convex quadratic programming |
| Non-linear problems | Needs hidden layers | Kernels |
| Non-separable data | Does not converge | Handled by soft margin |

### 7.3 SVM vs Logistic Regression

| Basis | Logistic regression | SVM |
|---|---|---|
| Loss | Log loss | Hinge loss |
| Output | Probability | Signed distance (class label) |
| Depends on | All training points | Support vectors only |
| Non-linearity | Feature engineering | Kernel trick |

### 7.4 Kernel functions

| Kernel | Formula | Boundary | Parameters |
|---|---|---|---|
| Linear | $\mathbf{x}\cdot\mathbf{z}$ | Straight hyperplane | C |
| Polynomial | $(\mathbf{x}\cdot\mathbf{z}+c)^d$ | Polynomial curves | d, c, C |
| RBF | $e^{-\gamma\lVert\mathbf{x}-\mathbf{z}\rVert^2}$ | Flexible, local | γ, C |
| Sigmoid | $\tanh(\kappa\,\mathbf{x}\cdot\mathbf{z}+c)$ | Neural-network-like | κ, c, C |

### 7.5 Primal vs Dual formulation

| Basis | Primal | Dual |
|---|---|---|
| Variables | $\mathbf{w},b$ (d + 1) | $\alpha_i$ (n) |
| Data appear as | Feature vectors | **Dot products** $\mathbf{x}_i\cdot\mathbf{x}_j$ |
| Kernels possible | No | **Yes** |
| Sparse solution | – | Yes (only support vectors have α > 0) |

### 7.6 Effect of hyper-parameters

| Parameter | Large value | Small value |
|---|---|---|
| C | Narrow margin, overfitting | Wide margin, underfitting |
| γ (RBF) | Very local boundary, overfitting | Smooth boundary, underfitting |
| Degree d (poly) | Complex curve, overfitting | Nearly linear |

---

## 8. Exam Questions and Answers

### 2-Mark Questions

**Q1. What is a support vector?**
A training point that lies exactly on the margin boundary ($y_i(\mathbf{w}\cdot\mathbf{x}_i+b)=1$, with $\alpha_i>0$); only these points determine the separating hyperplane.

**Q2. Define margin in SVM.**
The distance between the separating hyperplane and the nearest training points; its width is $2/\lVert\mathbf{w}\rVert$.

**Q3. Why do we maximise the margin?**
A wider margin makes the classifier more robust to noise and gives better generalisation (lower risk of overfitting).

**Q4. What is the objective function of a hard-margin SVM?**
Minimise $\tfrac12\lVert\mathbf{w}\rVert^2$ subject to $y_i(\mathbf{w}\cdot\mathbf{x}_i+b)\ge1$ for all i.

**Q5. What are slack variables?**
Non-negative variables $\xi_i$ that allow points to violate the margin (or be misclassified) in a soft-margin SVM.

**Q6. What is the role of the parameter C?**
It controls the trade-off between a wide margin and the number of margin violations; large C gives a narrow margin and fewer violations.

**Q7. What is a kernel function?**
A function $K(\mathbf{x},\mathbf{z})=\varphi(\mathbf{x})\cdot\varphi(\mathbf{z})$ that gives the dot product in a high-dimensional feature space without computing the mapping explicitly.

**Q8. Name four commonly used kernels.**
Linear, polynomial, RBF (Gaussian) and sigmoid.

**Q9. What is the kernel trick?**
Replacing the dot products in the SVM dual and decision function with kernel values so that a non-linear boundary can be learned efficiently.

**Q10. Why is SVM training a convex optimisation problem?**
The objective $\tfrac12\lVert\mathbf{w}\rVert^2$ is convex and the constraints are linear, so there is one global minimum and no local minima.

**Q11. State Mercer's condition in one line.**
A kernel is valid if it is symmetric and positive semi-definite, i.e., its Gram matrix has non-negative eigenvalues.

---

### 5-Mark Questions

**Q1. Explain the concept of maximum margin and derive the margin width of a linear SVM.**
*Answer:* Many separating hyperplanes (diagram 4.1) → margin and support vectors (diagram 4.2) → canonical scaling $y_i(\mathbf{w}\cdot\mathbf{x}_i+b)\ge1$ → derivation of width $2/\lVert\mathbf{w}\rVert$ (Section 3.1) → hence minimise $\tfrac12\lVert\mathbf{w}\rVert^2$.

**Q2. Explain the soft-margin SVM and the role of slack variables and the parameter C.**
*Answer:* Need for soft margin (noise/overlap) → constraint $y_i(\mathbf{w}\cdot\mathbf{x}_i+b)\ge1-\xi_i$, meaning of $\xi=0$, $0<\xi\le1$, $\xi>1$ → objective $\tfrac12\lVert\mathbf{w}\rVert^2+C\sum\xi_i$ → effect of C (diagram 4.6, Table 7.6) → hinge loss.

**Q3. Formulate the SVM as a quadratic programming problem and obtain the dual.**
*Answer:* Primal QP → Lagrangian → conditions $\mathbf{w}=\sum\alpha_iy_i\mathbf{x}_i$, $\sum\alpha_iy_i=0$ → dual objective (Section 3.2) → KKT (α > 0 only for support vectors) → decision function.

**Q4. What is the kernel trick? Explain with a polynomial kernel example.**
*Answer:* Mapping to a higher dimension (diagram 4.5), dual uses only dot products → $K(\mathbf{x},\mathbf{z})=\varphi(\mathbf{x})\cdot\varphi(\mathbf{z})$ → $(\mathbf{x}\cdot\mathbf{z})^2$ example with value 25 (Example 4) → list of kernels (Table 7.4).

**Q5. Explain the RBF kernel and the effect of its parameter γ.**
*Answer:* Formula $e^{-\gamma\lVert\mathbf{x}-\mathbf{z}\rVert^2}$, similarity interpretation (Example 7), infinite-dimensional feature space → small γ underfits, large γ overfits (diagram 4.7) → choose γ and C by cross-validation.

**Q6. List the advantages and disadvantages of SVMs and give applications.**
*Answer:* Advantages: effective in high dimensions, convex (global optimum), compact model (support vectors), kernels. Disadvantages: slow for large n (O(n²)–O(n³)), parameter sensitivity, scaling needed, no probabilities. Applications: text classification, face detection, bioinformatics, handwriting recognition.

---

### 10-Mark Questions

**Q1. Explain the maximum-margin linear separator. Formulate SVM training as a quadratic programming problem, derive the dual, and explain the role of support vectors.**

*Answer outline:*
1. **Margin concept:** hyperplane, margin, support vectors; diagram 4.2; why maximum margin (generalisation).
2. **Canonical form and margin width** $2/\lVert\mathbf{w}\rVert$ (derivation 3.1) → primal QP: $\min\tfrac12\lVert\mathbf{w}\rVert^2$ s.t. $y_i(\mathbf{w}\cdot\mathbf{x}_i+b)\ge1$.
3. **Lagrangian and dual** (derivation 3.2); flowchart 4.4.
4. **KKT condition:** $\alpha_i>0$ only for support vectors; $\mathbf{w}=\sum\alpha_iy_i\mathbf{x}_i$; $b$ from a support vector; decision function.
5. **Numerical:** Example 2 (α = (¼, 0, ¼), w = (0.5, 0.5), b = −2, margin 2.828).
6. **Soft-margin extension:** slack, C, $0\le\alpha_i\le C$.

**Q2. Explain how SVMs learn non-linear functions using kernels. Describe commonly used kernels and the choice of hyper-parameters.**

*Answer outline:*
1. **Limitation of linear separators;** feature mapping $\varphi$ (diagrams 4.5 and 4.8; Examples 5 and 6).
2. **Kernel trick:** dual uses only dot products; $K(\mathbf{x},\mathbf{z})=\varphi(\mathbf{x})\cdot\varphi(\mathbf{z})$; kernel SVM dual and decision function; polynomial identity (3.4) with numerical Example 4 (K = 25).
3. **Kernels:** linear, polynomial, RBF, sigmoid (Table 7.4); **Mercer's condition** (Gram matrix symmetric PSD).
4. **Hyper-parameters:** C, γ, d; effects (Table 7.6, diagram 4.7); selection by grid search with cross-validation (6.5); feature scaling.
5. **Example:** XOR or circles solved by RBF/polynomial kernel (Example 6, 6.4).
6. Advantages and disadvantages.

**Q3. Describe the soft-margin SVM in detail and compare it with the hard-margin SVM. Show that the dual of the soft-margin SVM has the constraint 0 ≤ αᵢ ≤ C and interpret the three possible positions of a training point.**

*Answer outline:*
1. **Motivation:** noise, overlapping classes, outlier sensitivity of the hard margin (diagram 4.3).
2. **Primal:** $\min\tfrac12\lVert\mathbf{w}\rVert^2+C\sum\xi_i$ s.t. $y_i(\mathbf{w}\cdot\mathbf{x}_i+b)\ge1-\xi_i$, $\xi_i\ge0$; meaning of ξ; hinge-loss form (3.5).
3. **Dual:** derivation of $C-\alpha_i-\mu_i=0\Rightarrow\alpha_i\le C$ (3.3).
4. **Interpretation:** $\alpha_i=0$ → outside margin; $0<\alpha_i<C$ → on the margin (support vectors); $\alpha_i=C$ → inside margin or misclassified.
5. **Numerical:** Example 3 (slack 0, 0.6, 0.8, 1.5; objective 6.3).
6. **Table 7.1** and the effect of C (diagram 4.6).

---

### Numerical Questions

**N1.** Positive example at x = 3 and negative example at x = 1 (one-dimensional data). Find the maximum-margin classifier using the dual.

*Solution:* $\alpha_1=\alpha_3=\alpha$ (from $\sum\alpha_iy_i=0$). Dual: $L_D=2\alpha-\tfrac12\alpha^2(x_+-x_-)^2=2\alpha-\tfrac12\alpha^2(4)=2\alpha-2\alpha^2$; $dL_D/d\alpha=2-4\alpha=0\Rightarrow\alpha=\tfrac12$. $w=\alpha(3-1)=1$; $b=1-w(3)=-2$. Boundary: $x-2=0\Rightarrow x=\mathbf{2}$; margin width $=2/\lvert w\rvert=\mathbf{2}$ ✔ (distance between the two points).

**N2.** Find the distance of the point (3, 2) from the hyperplane $2x_1+x_2-3=0$ and its class.

*Solution:* $f=2(3)+2-3=5>0$ → class **+1**; $\lVert\mathbf{w}\rVert=\sqrt5$; distance $=5/\sqrt5=\sqrt5=\mathbf{2.236}$.

**N3.** Compute the polynomial kernel $(\mathbf{x}\cdot\mathbf{z}+1)^2$ for $\mathbf{x}=(1,2)$, $\mathbf{z}=(3,1)$.

*Solution:* $\mathbf{x}\cdot\mathbf{z}=5$; $K=(5+1)^2=\mathbf{36}$.

**N4.** Compute the RBF kernel for γ = 1, $\mathbf{x}=(0,0)$, $\mathbf{z}=(1,1)$.

*Solution:* $\lVert\mathbf{x}-\mathbf{z}\rVert^2=2$; $K=e^{-2}=\mathbf{0.135}$.

**N5.** With $\lVert\mathbf{w}\rVert^2=1$, C = 2, the slack values are 0, 0.6, 0.8, 1.5. Find the soft-margin objective. Which point is misclassified?

*Solution:* $\sum\xi=2.9$; objective $=\tfrac12(1)+2(2.9)=\mathbf{6.3}$. The point with $\xi=1.5>1$ is **misclassified**.

**N6.** For the hyperplane $0.5x_1+0.5x_2-2=0$ the values of f at three training points are +1, +1.5 and −1. Which are support vectors?

*Solution:* Support vectors satisfy $y_if(\mathbf{x}_i)=1$: the points with $f=+1$ (class +1) and $f=-1$ (class −1). The point with $f=1.5$ is outside the margin ($\alpha=0$), not a support vector.

**N7.** Using $\alpha=(\tfrac14,0,\tfrac14)$, $y=(+1,+1,-1)$ and points (3,3), (4,3), (1,1), compute f(2,3) from the dual form with b = −2.

*Solution:* $f=\tfrac14(+1)(3\cdot2+3\cdot3)+\tfrac14(-1)(1\cdot2+1\cdot3)+(-2)=\tfrac14(15)-\tfrac14(5)-2=3.75-1.25-2=\mathbf{0.5}$ → class **+1**.

---

## 9. Unit Revision

### Important definitions

- **Margin:** distance from the hyperplane to the nearest points; width $2/\lVert\mathbf{w}\rVert$.
- **Support vectors:** points on the margin boundaries (α > 0).
- **Soft margin:** allows slack $\xi_i$; trade-off controlled by C.
- **QP:** quadratic objective with linear constraints (convex ⇒ global optimum).
- **Kernel:** $K(\mathbf{x},\mathbf{z})=\varphi(\mathbf{x})\cdot\varphi(\mathbf{z})$.

### Important formulas

- Hyperplane $\mathbf{w}\cdot\mathbf{x}+b=0$; constraint $y_i(\mathbf{w}\cdot\mathbf{x}_i+b)\ge1$; margin $=2/\lVert\mathbf{w}\rVert$
- Primal: $\min\tfrac12\lVert\mathbf{w}\rVert^2\ (+\,C\sum\xi_i)$
- $\mathbf{w}=\sum\alpha_iy_i\mathbf{x}_i$; $\sum\alpha_iy_i=0$
- Dual: $\max\sum\alpha_i-\tfrac12\sum\alpha_i\alpha_jy_iy_jK(\mathbf{x}_i,\mathbf{x}_j)$, $0\le\alpha_i\le C$
- $f(\mathbf{x})=\operatorname{sign}(\sum\alpha_iy_iK(\mathbf{x}_i,\mathbf{x})+b)$
- Polynomial $(\mathbf{x}\cdot\mathbf{z}+c)^d$; RBF $e^{-\gamma\lVert\mathbf{x}-\mathbf{z}\rVert^2}$

### Important diagrams

Maximum-margin hyperplane with support vectors; slack variables; 1-D → 2-D feature map; XOR mapping; effect of C and γ; primal-to-dual flowchart.

### Important algorithms

Dual QP solution (SMO); kernel SVM prediction.

### Quick revision points

- Only **support vectors** matter; other points have α = 0.
- Maximising the margin = minimising $\lVert\mathbf{w}\rVert^2$.
- Convex QP → **one global optimum** (no local minima).
- Dual form depends only on dot products → **kernels**.
- Large C / large γ → overfitting; small C / small γ → underfitting.
- RBF kernel has infinite-dimensional feature space; K = 1 for identical points.
- Always standardise features; tune C and γ with cross-validation.
- Worked example to remember: (3,3)+, (4,3)+, (1,1)− → w = (0.5, 0.5), b = −2, margin 2.828.

### Common mistakes to avoid

- Writing the margin as $1/\lVert\mathbf{w}\rVert$ instead of **$2/\lVert\mathbf{w}\rVert$** for the full width.
- Forgetting the constraint $\sum\alpha_iy_i=0$ in the dual.
- Treating every training point as a support vector (only α > 0 points are).
- Using $0\le\alpha_i$ (hard margin) when the question is about soft margin ($\le C$).
- Confusing the effect of C: **large C = less tolerance for errors**.
- Saying the kernel trick explicitly computes the high-dimensional features (it avoids doing so).
- Forgetting to compute b (use a support vector).
- Not scaling features before applying an RBF kernel.

---

## 10. Final Syllabus Checklist

| # | Syllabus Topic | Covered |
|---|---|---|
| 1 | Maximum Margin Linear Separators | ✅ (2.1) |
| 2 | Quadratic Programming for Maximum Margin Separators | ✅ (2.2) |
| 3 | Kernels for Learning Non-linear Functions | ✅ (2.3) |

**All topics of Unit 7 are covered.**
