# Unit 3 – Regression and Classification

> **Syllabus:** Simple Linear Regression · Multiple Linear Regression · Least Square · Gradient Descent · Linear Classification · Logistic Regression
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

Regression and classification are the two main problems of **supervised learning** (Unit 1):

- **Regression** predicts a **continuous** value (house price, temperature).
- **Classification** predicts a **discrete class** (spam / not spam, pass / fail).

This unit introduces the simplest and most widely used models for both: **linear regression** (fitted by *least squares* or *gradient descent*) and **linear classifiers**, ending with **logistic regression**. The ideas here (cost function, parameter learning, gradient descent) are the foundation of neural networks (Unit 6) and SVMs (Unit 7). It uses vectors, matrices and norms from Unit 2.

| Topic | One-line summary |
|---|---|
| Simple linear regression | Fit a straight line with one input feature |
| Multiple linear regression | Fit a hyperplane with several input features |
| Least square | Choose parameters that minimise the sum of squared errors |
| Gradient descent | Iterative algorithm to minimise a cost function |
| Linear classification | Separate classes with a linear decision boundary |
| Logistic regression | Linear model + sigmoid to predict class probability |

---

## 2. Detailed Theory

### 2.1 Simple Linear Regression

**Definition:** *Simple linear regression models the relationship between one independent variable (feature) x and one continuous dependent variable (target) y by fitting a straight line.*

$$\hat{y} = \beta_0 + \beta_1 x$$

- $\beta_0$ = **intercept** (value of ŷ when x = 0)
- $\beta_1$ = **slope** (change in ŷ for a unit change in x)
- **Residual (error)** for sample i: $e_i = y_i - \hat{y}_i$

**Working:** the line is chosen so that the total error between actual and predicted values is as small as possible (least squares, Section 2.3).

**Assumptions of linear regression**
1. **Linearity** – y depends linearly on the parameters/features.
2. **Independence** of errors.
3. **Homoscedasticity** – constant variance of errors.
4. **Normality** of errors (needed for inference).
5. **No multicollinearity** (for multiple regression) – features are not strongly correlated with each other.

**Evaluation measures:** MSE, RMSE, MAE and the coefficient of determination $R^2$ (Section 3).

**Advantages:** simple, fast, interpretable. **Disadvantages:** can only model linear relationships, sensitive to outliers, poor when assumptions are violated.

**Example:** predicting marks (y) from study hours (x).

---

### 2.2 Multiple Linear Regression

**Definition:** *Multiple linear regression models a continuous target as a linear combination of two or more independent variables.*

$$\hat{y} = \beta_0 + \beta_1x_1 + \beta_2x_2 + \dots + \beta_nx_n$$

**Matrix form:** with $x_0 = 1$ added to every sample, $\hat{\mathbf{y}} = X\boldsymbol{\beta}$ where X is the m × (n+1) design matrix (first column all ones) and $\boldsymbol{\beta}$ is the parameter vector.

- Each $\beta_j$ is the change in ŷ for a unit change in $x_j$ **keeping other features constant**.
- Geometrically: a line (1 feature), a plane (2 features), a **hyperplane** (more).
- **Multicollinearity** (highly correlated features) makes estimates unstable; **feature scaling** helps gradient descent.
- **Adjusted R²** is used instead of R² because R² never decreases when features are added.
- **Regularisation:** to control overfitting, a norm penalty is added — Ridge ($\lambda\|\boldsymbol\beta\|_2^2$) or Lasso ($\lambda\|\boldsymbol\beta\|_1$) (norms: Unit 2).

**Example:** house price from area, number of bedrooms and age of the house.

---

### 2.3 Least Square

**Definition:** *The method of least squares chooses the parameters that minimise the sum of the squares of the residuals (SSE) between actual and predicted values.*

$$SSE = J(\boldsymbol\beta) = \sum_{i=1}^{m}(y_i-\hat{y}_i)^2$$

**Why squares?** (1) positive and negative errors do not cancel, (2) large errors are penalised more, (3) the function is smooth and convex, so it has a single global minimum and can be differentiated easily.

**Two ways to find the minimum:**
1. **Closed-form (Normal Equation):** set the derivative to zero and solve directly.
 - Simple regression: $\beta_1 = S_{xy}/S_{xx}$, $\beta_0 = \bar{y}-\beta_1\bar{x}$.
 - Multiple regression: $\boldsymbol\beta = (X^TX)^{-1}X^T\mathbf{y}$.
2. **Iterative:** gradient descent (Section 2.4).

**Properties of the least-squares line:** it passes through the point $(\bar{x},\bar{y})$; the sum of residuals is zero; residuals are uncorrelated with x.

**Limitation:** $X^TX$ must be invertible (fails with perfectly correlated features); computing the inverse is costly for very many features (O(n³)).

---

### 2.4 Gradient Descent

**Definition:** *Gradient descent is an iterative optimisation algorithm that minimises a cost function by repeatedly moving the parameters in the direction of the negative gradient (steepest descent).*

**Update rule:**

$$\theta_j := \theta_j - \alpha\,\frac{\partial J(\boldsymbol\theta)}{\partial\theta_j}\qquad(\text{updated simultaneously for all } j)$$

- $\alpha$ = **learning rate** (step size)
- $\partial J/\partial\theta_j$ = slope of the cost in direction j

**Working principle:** start with random/zero parameters → compute the gradient → take a small step downhill → repeat until the cost stops decreasing (convergence). For linear regression the cost is a convex bowl, so gradient descent reaches the global minimum.

**Effect of learning rate**
- Too small → very slow convergence.
- Too large → overshoots, oscillates or **diverges**.
- Suitable → smooth decrease of cost.

**Variants**

| Variant | Data used per update | Remarks |
|---|---|---|
| Batch GD | All m samples | Stable, slow for large data |
| Stochastic GD (SGD) | 1 sample | Fast, noisy path |
| Mini-batch GD | A small batch (e.g., 32) | Best compromise; most used |

**Practical tips:** scale features (standardise) so that the contours are circular; plot cost vs iterations to check convergence; for non-convex functions (neural networks) gradient descent may stop at a local minimum.

**Complexity:** O(k·m·n) for k iterations, m samples, n features — better than the normal equation when n is very large.

---

### 2.5 Linear Classification

**Definition:** *A linear classifier assigns a class label by comparing a linear function of the features with a threshold; the decision boundary is a straight line (2-D), plane (3-D) or hyperplane (n-D).*

$$f(\mathbf{x}) = \mathbf{w}^T\mathbf{x} + b,\qquad \hat{y} = \begin{cases}+1 & f(\mathbf{x}) \ge 0\\ -1 & f(\mathbf{x}) < 0\end{cases}$$

- $\mathbf{w}$ = weight vector (perpendicular to the boundary), b = bias.
- **Decision boundary:** $\mathbf{w}^T\mathbf{x}+b = 0$.
- Signed distance of a point from the boundary: $\dfrac{\mathbf{w}^T\mathbf{x}+b}{\|\mathbf{w}\|_2}$.
- **Linearly separable data:** classes can be separated perfectly by a hyperplane.

**Multi-class extension:** *One-vs-Rest* (one classifier per class) or *One-vs-One* (one classifier per pair of classes); softmax regression handles multi-class directly.

**Examples of linear classifiers:** Perceptron (Unit 6), Logistic Regression, Linear SVM (Unit 7), Linear Discriminant Analysis (Unit 10).

**Limitation:** cannot solve problems that are not linearly separable, such as **XOR**; these need non-linear models (kernels, multilayer networks).

**Why not use linear regression for classification?** Its output is unbounded (can be < 0 or > 1), it is sensitive to outliers, and its squared-error loss is not suited to class labels. Logistic regression fixes this.

---

### 2.6 Logistic Regression

**Definition:** *Logistic regression is a supervised classification algorithm that models the probability that an input belongs to a class by applying the sigmoid (logistic) function to a linear combination of the features.*

(Despite the word "regression" in its name, it is a **classification** method.)

**Model:**

$$z = \mathbf{w}^T\mathbf{x}+b,\qquad p = P(y=1\mid\mathbf{x}) = \sigma(z) = \frac{1}{1+e^{-z}}$$

**Properties of the sigmoid:** output lies between 0 and 1 (a valid probability); σ(0) = 0.5; σ(z) → 1 as z → +∞ and → 0 as z → −∞; derivative σ′(z) = σ(z)(1−σ(z)).

**Decision rule:** predict class 1 if $p \ge 0.5$, i.e., if $z \ge 0$ (threshold may be changed, e.g., for medical screening). The **decision boundary** $\mathbf{w}^T\mathbf{x}+b=0$ is linear, so logistic regression is a linear classifier.

**Log-odds interpretation:** $\ln\dfrac{p}{1-p} = \mathbf{w}^T\mathbf{x}+b$ — the log-odds (logit) are linear in the features. Increasing $x_j$ by 1 multiplies the odds by $e^{w_j}$.

**Cost function – Binary Cross-Entropy (Log Loss):**

$$J(\mathbf{w},b) = -\frac{1}{m}\sum_{i=1}^{m}\Big[y_i\ln p_i + (1-y_i)\ln(1-p_i)\Big]$$

It is convex, and heavily penalises confident wrong predictions. (Squared error is *not* used because with the sigmoid it becomes non-convex.) The parameters are learned by **gradient descent** (or by maximum likelihood).

**Multi-class:** One-vs-Rest or **softmax (multinomial) regression**.

**Advantages:** outputs probabilities, simple and fast, interpretable, works well for linearly separable data. **Disadvantages:** only linear boundaries, can overfit with many features (use regularisation), assumes no strong multicollinearity.

**Applications:** spam detection, disease diagnosis, credit-default prediction, customer churn.

---

## 3. Mathematical Formulas and Derivations

### 3.1 Key formulas

| Formula | Symbols | Purpose |
|---|---|---|
| $\hat{y} = \beta_0+\beta_1x$ | β₀ intercept, β₁ slope | Simple linear regression |
| $\beta_1 = \dfrac{S_{xy}}{S_{xx}} = \dfrac{\sum(x_i-\bar{x})(y_i-\bar{y})}{\sum(x_i-\bar{x})^2}$ | x̄, ȳ = means | Slope |
| $\beta_0 = \bar{y}-\beta_1\bar{x}$ | | Intercept |
| $\boldsymbol\beta = (X^TX)^{-1}X^T\mathbf{y}$ | X design matrix | Normal equation |
| $J = \dfrac{1}{2m}\sum(\hat{y}_i-y_i)^2$ | m samples | Cost (MSE form) |
| $\theta_j := \theta_j-\alpha\,\partial J/\partial\theta_j$ | α learning rate | Gradient descent |
| $SST=\sum(y_i-\bar{y})^2$, $SSE=\sum(y_i-\hat{y}_i)^2$ | | Total / residual variation |
| $R^2 = 1-\dfrac{SSE}{SST}$ | | Goodness of fit (0 to 1) |
| $\text{Adj }R^2 = 1-(1-R^2)\dfrac{m-1}{m-n-1}$ | n features | Penalises extra features |
| $RMSE=\sqrt{MSE},\; MAE=\frac{1}{m}\sum\lvert y_i-\hat{y}_i\rvert$ | | Error measures |
| $\sigma(z)=\dfrac{1}{1+e^{-z}}$ | | Sigmoid |
| $J=-\frac{1}{m}\sum[y\ln p+(1-y)\ln(1-p)]$ | p = predicted probability | Log loss |

### 3.2 Derivation: least-squares estimates for simple linear regression

Minimise $J(\beta_0,\beta_1)=\sum_{i=1}^{m}(y_i-\beta_0-\beta_1x_i)^2$.

**Step 1 – derivative w.r.t. β₀ set to zero:**
$$\frac{\partial J}{\partial\beta_0} = -2\sum(y_i-\beta_0-\beta_1x_i)=0 \;\Rightarrow\; \sum y_i = m\beta_0+\beta_1\sum x_i$$

**Step 2 – derivative w.r.t. β₁ set to zero:**
$$\frac{\partial J}{\partial\beta_1} = -2\sum x_i(y_i-\beta_0-\beta_1x_i)=0 \;\Rightarrow\; \sum x_iy_i = \beta_0\sum x_i+\beta_1\sum x_i^2$$

These two are the **normal equations**.

**Step 3 – solve.** Dividing Step 1 by m gives $\bar{y}=\beta_0+\beta_1\bar{x}$, i.e.

$$\boxed{\beta_0 = \bar{y}-\beta_1\bar{x}}$$

Substituting into Step 2 and simplifying:

$$\boxed{\beta_1 = \frac{\sum(x_i-\bar{x})(y_i-\bar{y})}{\sum(x_i-\bar{x})^2} = \frac{S_{xy}}{S_{xx}}}\;\;∎$$

### 3.3 Derivation: Normal equation for multiple regression

$$J(\boldsymbol\beta) = (\mathbf{y}-X\boldsymbol\beta)^T(\mathbf{y}-X\boldsymbol\beta) = \mathbf{y}^T\mathbf{y}-2\boldsymbol\beta^TX^T\mathbf{y}+\boldsymbol\beta^TX^TX\boldsymbol\beta$$

Take the gradient with respect to $\boldsymbol\beta$ and set it to zero:

$$\nabla_{\boldsymbol\beta}J = -2X^T\mathbf{y}+2X^TX\boldsymbol\beta = 0 \;\Rightarrow\; X^TX\boldsymbol\beta = X^T\mathbf{y}$$

$$\boxed{\boldsymbol\beta = (X^TX)^{-1}X^T\mathbf{y}}\;\;∎$$

(valid when $X^TX$ is invertible).

### 3.4 Gradient-descent updates for linear regression

With $J(w,b)=\dfrac{1}{2m}\sum_{i=1}^{m}(wx_i+b-y_i)^2$:

$$\frac{\partial J}{\partial w}=\frac{1}{m}\sum(\hat{y}_i-y_i)x_i,\qquad \frac{\partial J}{\partial b}=\frac{1}{m}\sum(\hat{y}_i-y_i)$$

$$w := w-\alpha\frac{\partial J}{\partial w},\qquad b := b-\alpha\frac{\partial J}{\partial b}$$

(The factor ½ cancels the 2 from differentiating the square.)

### 3.5 Derivation: gradient of the log loss in logistic regression

For one sample, $p=\sigma(z)$, $z=\mathbf{w}^T\mathbf{x}+b$, loss $L=-[y\ln p+(1-y)\ln(1-p)]$.

1. $\dfrac{\partial L}{\partial p} = -\dfrac{y}{p}+\dfrac{1-y}{1-p} = \dfrac{p-y}{p(1-p)}$
2. $\dfrac{\partial p}{\partial z}=p(1-p)$ (sigmoid derivative)
3. Chain rule: $\dfrac{\partial L}{\partial z}=\dfrac{p-y}{p(1-p)}\cdot p(1-p)=p-y$
4. Since $\partial z/\partial w_j=x_j$ and $\partial z/\partial b=1$:

$$\boxed{\frac{\partial L}{\partial w_j}=(p-y)x_j,\qquad \frac{\partial L}{\partial b}=(p-y)}$$

Averaged over the data: $\dfrac{\partial J}{\partial w_j}=\dfrac{1}{m}\sum(p_i-y_i)x_{ij}$. The update rule has the **same form as linear regression**, but with $p=\sigma(z)$ instead of $\hat{y}=z$.

### 3.6 Origin of the log loss (maximum likelihood)

For a Bernoulli outcome, $P(y\mid\mathbf{x})=p^{y}(1-p)^{1-y}$. The likelihood of m independent samples is $\prod p_i^{y_i}(1-p_i)^{1-y_i}$; taking the log and negating gives the cross-entropy cost, so **minimising log loss = maximising likelihood**.

---

## 4. Diagrams and Visual Representations

### 4.1 Simple linear regression line with residuals

```
  y |                              .
    |                        .   /
    |                  . |  /           ŷ = β0 + β1 x
    |               ___ e|/             (e = residual = y - ŷ)
    |          .  /      .
    |        . /   .
    |    .  /
    |  . /
    |  /
    +---------------------------- x
   (points = data, line = fitted model,
    vertical gaps = residuals whose squares are minimised)
```

### 4.2 Multiple regression as a plane (2 features)

```
        y
        |        / /  fitted plane
        |      / /    y^ = b0 + b1*x1 + b2*x2
        |    / /
        |  / /
        +-----------> x1
       /
      x2
```

### 4.3 Gradient descent on a convex cost curve

```
  J(w)
   |  \                     /
   |   \                   /
   |    \                 /
   |     \ 1            4/        start at 1, move downhill:
   |      \  2        3 /         1 -> 2 -> 3 -> minimum
   |       \_ _ _ . _ _/          step size = alpha x slope
   |            ^min
   +------------------------- w
```

### 4.4 Effect of learning rate

```
 Too small           Suitable            Too large
 J |\                J |\                J |   /\    /\
   | \  (very slow)    | \                 |  /  \  /  \   (diverges)
   |  \.....           |  \__              | /    \/
   +------- iter       +------- iter       +------- iter
```

### 4.5 Gradient-descent algorithm flowchart

```mermaid
flowchart TD
    A[Initialise parameters w, b] --> B[Compute predictions and cost J]
    B --> C[Compute gradients dJ/dw, dJ/db]
    C --> D[Update w := w - alpha dJ/dw; b := b - alpha dJ/db]
    D --> E{Converged or max iterations?}
    E -- No --> B
    E -- Yes --> F[Return final parameters]
```

### 4.6 Linear classifier – decision boundary

```
  x2 |  o   o   /
     |    o   /     + +
     |  o   /     +   +      Boundary: w1 x1 + w2 x2 + b = 0
     |    /   +     +        Side where w^T x + b > 0  ->  class +
     |  /  +                 Side where w^T x + b < 0  ->  class o
     +---------------- x1
```

### 4.7 Sigmoid function

```
 p |                  ______________  1.0
   |              .-''
   |            .'
 0.5|----------*             <- p = 0.5 at z = 0 (decision threshold)
   |         .'
   |    _..-'
   |__--
   +----------|----------------- z
              0
```

### 4.8 Logistic regression as a single neuron

```
  x1 --w1--\
  x2 --w2---\
  .         (SUM) --> z = w.x + b --> [ sigmoid ] --> p = P(y=1|x) --> threshold 0.5 --> class
  xn --wn---/
        b (bias)
```

---

## 5. Solved Examples

### Example 1 – Simple linear regression (least squares)

**Problem:** Fit a least-squares line to x = (1, 2, 3, 4, 5), y = (2, 4, 5, 4, 5). Predict y for x = 6 and find R².

**Solution:** $\bar{x}=3$, $\bar{y}=4$.

| x | y | x − x̄ | y − ȳ | (x−x̄)(y−ȳ) | (x−x̄)² |
|---|---|---|---|---|---|
| 1 | 2 | −2 | −2 | 4 | 4 |
| 2 | 4 | −1 | 0 | 0 | 1 |
| 3 | 5 | 0 | 1 | 0 | 0 |
| 4 | 4 | 1 | 0 | 0 | 1 |
| 5 | 5 | 2 | 1 | 2 | 4 |
| **Sum** | | | | **6** | **10** |

- $\beta_1 = 6/10 = 0.6$
- $\beta_0 = 4-0.6(3) = 2.2$
- **Line:** $\hat{y}=2.2+0.6x$; for x = 6: $\hat{y}=2.2+3.6=\mathbf{5.8}$

**R²:** predictions 2.8, 3.4, 4.0, 4.6, 5.2 → residuals −0.8, 0.6, 1.0, −0.6, −0.2 (sum = 0 ✔). SSE = 0.64+0.36+1.00+0.36+0.04 = 2.4; SST = 4+0+1+0+1 = 6. $R^2 = 1-2.4/6 = \mathbf{0.6}$ → the line explains 60% of the variation in y.

### Example 2 – Multiple linear regression (normal equation)

**Problem:** Fit $\hat{y}=\beta_0+\beta_1x_1+\beta_2x_2$ to the data:

| x₁ | x₂ | y |
|---|---|---|
| 1 | 1 | 4 |
| 2 | 1 | 6 |
| 1 | 2 | 5 |
| 2 | 2 | 7 |

**Solution:** Build the sums: n = 4, Σx₁ = 6, Σx₂ = 6, Σx₁² = 10, Σx₂² = 10, Σx₁x₂ = 9, Σy = 22, Σx₁y = 4+12+5+14 = 35, Σx₂y = 4+6+10+14 = 34.

Normal equations $X^TX\boldsymbol\beta=X^T\mathbf{y}$:

$$\begin{aligned}4\beta_0+6\beta_1+6\beta_2&=22\\6\beta_0+10\beta_1+9\beta_2&=35\\6\beta_0+9\beta_1+10\beta_2&=34\end{aligned}$$

- Subtract the 2nd from the 3rd: $-\beta_1+\beta_2=-1\Rightarrow\beta_2=\beta_1-1$.
- Put in the 1st: $4\beta_0+12\beta_1=28\Rightarrow\beta_0=7-3\beta_1$.
- Put both in the 2nd: $6(7-3\beta_1)+10\beta_1+9(\beta_1-1)=35\Rightarrow 33+\beta_1=35\Rightarrow\beta_1=2$.
- Hence $\beta_2=1$, $\beta_0=1$.

**Model:** $\hat{y}=1+2x_1+x_2$ (fits all four points exactly). Prediction for (x₁, x₂) = (3, 3): $1+6+3=\mathbf{10}$.

### Example 3 – Gradient descent on a simple function

**Problem:** Minimise $J(w)=(w-3)^2$ using α = 0.1 and w₀ = 0.

**Solution:** gradient = 2(w − 3).

| Iter | w | Gradient | New w = w − 0.1·grad |
|---|---|---|---|
| 0 → 1 | 0 | −6 | 0.6 |
| 1 → 2 | 0.6 | −4.8 | 1.08 |
| 2 → 3 | 1.08 | −3.84 | 1.464 |

w moves steadily toward the minimum at **w = 3**, with steps shrinking as the slope flattens.

### Example 4 – Gradient descent for linear regression (two iterations)

**Problem:** Data (1, 2), (2, 4), (3, 6); model ŷ = wx + b; start w = 0, b = 0; α = 0.1; $J=\frac{1}{2m}\sum(\hat{y}-y)^2$.

**Iteration 1:** ŷ = 0, errors (ŷ − y) = −2, −4, −6.
- $\partial J/\partial w=\frac{1}{3}[(-2)(1)+(-4)(2)+(-6)(3)]=-28/3=-9.333$
- $\partial J/\partial b=\frac{1}{3}(-2-4-6)=-4$
- $w=0-0.1(-9.333)=0.933$, $b=0-0.1(-4)=0.4$

**Iteration 2:** ŷ = 1.333, 2.267, 3.2; errors = −0.667, −1.733, −2.8.
- $\partial J/\partial w=\frac{1}{3}[-0.667-3.467-8.4]=-4.178$
- $\partial J/\partial b=\frac{1}{3}(-5.2)=-1.733$
- $w=0.933+0.418=1.351$, $b=0.4+0.173=0.573$

The parameters move toward the true line **y = 2x** (w → 2, b → 0) with more iterations.

### Example 5 – Linear classifier

**Problem:** A classifier has w = (1, 1), b = −3. Classify (1, 1) and (3, 2) and find the distance of (3, 2) from the boundary.

**Solution:**
- (1, 1): $f=1+1-3=-1<0$ → class **−1**
- (3, 2): $f=3+2-3=2\ge0$ → class **+1**
- Distance of (3, 2) = $\dfrac{|2|}{\|\mathbf{w}\|}=\dfrac{2}{\sqrt{2}}=\mathbf{1.414}$

### Example 6 – Logistic regression prediction

**Problem:** Pass/fail model with study hours x: $z=-4+0.8x$. Find P(pass) for x = 6 and x = 3, the decision boundary, and the log-loss when a student with x = 6 actually passed (y = 1).

**Solution:**
- x = 6: z = −4 + 4.8 = 0.8; $p=\dfrac{1}{1+e^{-0.8}}=\dfrac{1}{1+0.4493}=\mathbf{0.690}$ → predict **pass**
- x = 3: z = −1.6; $p=\dfrac{1}{1+e^{1.6}}=\dfrac{1}{1+4.953}=\mathbf{0.168}$ → predict **fail**
- Boundary: $z=0\Rightarrow x=4/0.8=\mathbf{5}$ hours (p = 0.5)
- Odds at x = 6: $0.690/0.310=2.226=e^{0.8}$ ✔
- Log loss (y = 1, p = 0.69): $-\ln(0.69)=\mathbf{0.371}$

---

## 6. Algorithms and Python Implementation

### 6.1 Batch gradient descent for linear regression (pseudocode)

```
Input : data (x_i, y_i), i = 1..m ; learning rate alpha ; iterations K
Initialise w = 0, b = 0
repeat K times:
    y_hat_i = w * x_i + b                    for all i
    dw = (1/m) * sum( (y_hat_i - y_i) * x_i )
    db = (1/m) * sum(  y_hat_i - y_i )
    w  = w - alpha * dw
    b  = b - alpha * db                      (simultaneous update)
return w, b
```

**Dry run:** see Example 4 (two iterations on data (1,2), (2,4), (3,6)).
**Complexity:** O(K·m·n) time, O(n) extra space.

### 6.2 Logistic regression training (pseudocode)

```
Initialise w = 0, b = 0
repeat until convergence:
    z_i = w . x_i + b
    p_i = 1 / (1 + exp(-z_i))
    dw  = (1/m) * sum( (p_i - y_i) * x_i )
    db  = (1/m) * sum(  p_i - y_i )
    w   = w - alpha * dw ;  b = b - alpha * db
Predict: class 1 if p >= 0.5 else class 0
```

**Dry run (one sample, one update):** sample x = 2, y = 1; start w = 0, b = 0; α = 0.1.
z = 0 → p = 0.5; $(p-y)=-0.5$; $dw=-0.5\times2=-1$, $db=-0.5$.
w = 0 + 0.1(1) = **0.1**, b = 0 + 0.05 = **0.05**. Next prediction for x = 2: z = 0.25, p ≈ 0.562 — moving toward 1 ✔.

### 6.3 Python – linear regression with gradient descent

```python
import numpy as np

x = np.array([1, 2, 3]);  y = np.array([2, 4, 6])
w, b, alpha = 0.0, 0.0, 0.1

for _ in range(1000):
    y_hat = w * x + b
    dw = np.mean((y_hat - y) * x)       # dJ/dw
    db = np.mean(y_hat - y)             # dJ/db
    w -= alpha * dw
    b -= alpha * db

print(w, b)                              # approaches w = 2, b = 0
```

### 6.4 Python – scikit-learn

```python
from sklearn.linear_model import LinearRegression, LogisticRegression
import numpy as np

# Linear regression (least squares)
X = np.array([[1], [2], [3], [4], [5]]);  y = np.array([2, 4, 5, 4, 5])
lin = LinearRegression().fit(X, y)
print(lin.intercept_, lin.coef_)         # about 2.2 and 0.6
print(lin.predict([[6]]))                # about 5.8

# Logistic regression
hours  = np.array([[1], [2], [3], [4], [6], [7], [8], [9]])
passed = np.array([0, 0, 0, 0, 1, 1, 1, 1])
clf = LogisticRegression().fit(hours, passed)
print(clf.predict_proba([[5]]))          # [P(fail), P(pass)]
```

**Complexity:** Normal equation ≈ O(m·n² + n³); gradient descent O(K·m·n).

---

## 7. Comparison Tables

### 7.1 Simple vs Multiple Linear Regression

| Basis | Simple | Multiple |
|---|---|---|
| Features | One | Two or more |
| Equation | $\beta_0+\beta_1x$ | $\beta_0+\beta_1x_1+\dots+\beta_nx_n$ |
| Fitted shape | Line | Plane / hyperplane |
| Solution | $S_{xy}/S_{xx}$ | $(X^TX)^{-1}X^Ty$ |
| Extra issue | – | Multicollinearity, feature selection |

### 7.2 Linear Regression vs Logistic Regression

| Basis | Linear Regression | Logistic Regression |
|---|---|---|
| Task | Regression | Classification |
| Output | Continuous value (−∞ to ∞) | Probability (0 to 1) |
| Function | $\hat{y}=\mathbf{w}^T\mathbf{x}+b$ | $p=\sigma(\mathbf{w}^T\mathbf{x}+b)$ |
| Cost | Mean squared error | Binary cross-entropy |
| Solution | Closed form or gradient descent | Gradient descent (no closed form) |
| Example | House price | Spam / not spam |

### 7.3 Normal Equation vs Gradient Descent

| Basis | Normal Equation | Gradient Descent |
|---|---|---|
| Learning rate | Not needed | Must be chosen |
| Iterations | None (one step) | Many |
| Complexity | O(n³) (matrix inverse) | O(K·m·n) |
| Large n (features) | Slow | Efficient |
| Feature scaling | Not required | Recommended |
| Applicability | Linear regression only | Any differentiable cost |

### 7.4 Batch vs Stochastic vs Mini-batch GD

| Basis | Batch | Stochastic | Mini-batch |
|---|---|---|---|
| Samples per update | m (all) | 1 | b (e.g., 32) |
| Speed per update | Slow | Very fast | Fast |
| Path | Smooth | Noisy | Slightly noisy |
| Memory | High | Low | Moderate |

### 7.5 Regression vs Classification

| Basis | Regression | Classification |
|---|---|---|
| Output | Continuous | Discrete class |
| Metrics | MSE, RMSE, R² | Accuracy, precision, recall, F1 |
| Models (this unit) | Linear regression | Linear classifier, logistic regression |

---

## 8. Exam Questions and Answers

### 2-Mark Questions

**Q1. What is simple linear regression?**
A supervised method that models the relationship between one independent variable and a continuous dependent variable by a straight line $\hat{y}=\beta_0+\beta_1x$.

**Q2. What is a residual?**
The difference between the actual and predicted value, $e_i=y_i-\hat{y}_i$.

**Q3. State the principle of least squares.**
Choose the parameters that minimise the sum of squares of the residuals, $SSE=\sum(y_i-\hat{y}_i)^2$.

**Q4. Write the normal equation of linear regression.**
$\boldsymbol\beta=(X^TX)^{-1}X^T\mathbf{y}$.

**Q5. What is the role of the learning rate in gradient descent?**
It controls the step size: too small → slow convergence, too large → overshooting or divergence.

**Q6. What is the sigmoid function? Give its range.**
$\sigma(z)=1/(1+e^{-z})$; it maps any real number into the range (0, 1), so it can be interpreted as a probability.

**Q7. What is a decision boundary?**
The surface where the classifier's score equals the threshold; for linear classifiers $\mathbf{w}^T\mathbf{x}+b=0$ (a line/plane/hyperplane) separating the classes.

**Q8. Why is logistic regression called a classification algorithm?**
Because it predicts a class (via a probability threshold of 0.5), even though the name contains "regression".

**Q9. What does R² indicate?**
The proportion of variance in the target explained by the model: $R^2=1-SSE/SST$.

---

### 5-Mark Questions

**Q1. Explain simple linear regression and derive the formulas for the slope and intercept.**
*Answer:* Define the model and residuals (2.1) → give the diagram 4.1 → write the least-squares cost → derive normal equations and the boxed results $\beta_1=S_{xy}/S_{xx}$, $\beta_0=\bar{y}-\beta_1\bar{x}$ (Section 3.2).

**Q2. Explain multiple linear regression. How are its parameters obtained using least squares?**
*Answer:* Equation and matrix form $\hat{\mathbf{y}}=X\boldsymbol\beta$ → meaning of each coefficient → derive the normal equation (3.3) → mention multicollinearity and Adjusted R² → short example (Example 2).

**Q3. Explain the gradient-descent algorithm with its variants.**
*Answer:* Definition and update rule → flowchart 4.5 → effect of learning rate (4.4) → batch/SGD/mini-batch table (7.4) → feature-scaling tip.

**Q4. What is linear classification? Explain the decision boundary and its limitations.**
*Answer:* Define $f(\mathbf{x})=\mathbf{w}^T\mathbf{x}+b$, sign rule, boundary diagram 4.6, signed distance formula, Example 5, and the XOR limitation.

**Q5. Explain logistic regression with the sigmoid function and cost function.**
*Answer:* Model $p=\sigma(\mathbf{w}^T\mathbf{x}+b)$ → sigmoid properties and graph 4.7 → decision rule and log-odds → log-loss formula and why squared error is avoided → gradient-descent update (3.5).

---

### 10-Mark Questions

**Q1. Explain linear regression (simple and multiple). Derive the least-squares estimates and solve a numerical problem.**

*Answer outline:*
1. **Definitions** and equations of simple and multiple regression; assumptions (2.1, 2.2).
2. **Diagram** 4.1 (line with residuals).
3. **Derivation** of the least-squares estimates (3.2) and of the normal equation (3.3).
4. **Numerical:** Example 1 (line $\hat{y}=2.2+0.6x$, prediction 5.8, R² = 0.6) or Example 2.
5. **Evaluation:** MSE, RMSE, R², Adjusted R².
6. **Advantages / disadvantages.**

**Q2. Explain gradient descent. Show how it is used to train a linear regression model with a numerical example.**

*Answer outline:*
1. Definition, update rule, working principle, learning-rate effect (2.4, 4.4).
2. **Derive** the gradients $\partial J/\partial w$ and $\partial J/\partial b$ (3.4).
3. **Algorithm** (6.1) and **flowchart** (4.5).
4. **Dry run:** Example 4 (w = 0.933, b = 0.4 after iteration 1; w = 1.351, b = 0.573 after iteration 2).
5. **Variants** table (7.4) and comparison with the normal equation (7.3).

**Q3. What is logistic regression? Explain the model, cost function and training procedure. How does it differ from linear regression?**

*Answer outline:*
1. Definition and model with sigmoid (2.6, diagram 4.7/4.8).
2. Decision rule, boundary and log-odds interpretation.
3. **Cost function** (log loss) and its origin from maximum likelihood (3.6).
4. **Derivation** of the gradient $(p-y)x$ (3.5) and algorithm (6.2).
5. **Numerical:** Example 6 (P(pass) = 0.69 at x = 6, boundary at x = 5).
6. **Table** 7.2 (linear vs logistic regression).

---

### Numerical Questions

**N1.** Fit a least-squares line for x = (1, 2, 3, 4), y = (2, 3, 5, 6) and predict y at x = 5.

*Solution:* $\bar{x}=2.5$, $\bar{y}=4$. Deviations: x: −1.5, −0.5, 0.5, 1.5; y: −2, −1, 1, 2. $S_{xy}=3+0.5+0.5+3=7$; $S_{xx}=2.25+0.25+0.25+2.25=5$. $\beta_1=7/5=1.4$; $\beta_0=4-1.4(2.5)=0.5$. Line: $\hat{y}=0.5+1.4x$; at x = 5: $\hat{y}=\mathbf{7.5}$.

**N2.** Compute σ(0), σ(2) and σ(−2).

*Solution:* σ(0) = 0.5. σ(2) = 1/(1 + e⁻²) = 1/(1 + 0.1353) = **0.881**. σ(−2) = 1/(1 + e²) = 1/(1 + 7.389) = **0.119** (note σ(−z) = 1 − σ(z)).

**N3.** Minimise $J(w)=w^2$ starting at w = 4 with α = 0.25. Show three iterations.

*Solution:* gradient = 2w. w₁ = 4 − 0.25(8) = **2**; w₂ = 2 − 0.25(4) = **1**; w₃ = 1 − 0.25(2) = **0.5** → w halves each step and converges to 0.

**N4.** A linear classifier has w = (2, −1), b = −1. Classify the points (2, 1) and (0, 3).

*Solution:* (2, 1): $2(2)-1(1)-1=2>0$ → class **+1**. (0, 3): $0-3-1=-4<0$ → class **−1**.

**N5.** In a logistic model the log-odds for an input are 1.386. Find the probability and the odds.

*Solution:* odds = $e^{1.386}=4$; $p=\dfrac{\text{odds}}{1+\text{odds}}=\dfrac{4}{5}=\mathbf{0.8}$.

**N6.** For a model with SSE = 2.4 and SST = 6, find R². What does it mean?

*Solution:* $R^2=1-2.4/6=\mathbf{0.6}$: the model explains 60% of the variation in y.

---

## 9. Unit Revision

### Important definitions

- **Regression:** predicting a continuous target. **Classification:** predicting a discrete class.
- **Least squares:** minimise $\sum(y_i-\hat{y}_i)^2$.
- **Gradient descent:** iterative minimisation by moving against the gradient.
- **Linear classifier:** class decided by the sign of $\mathbf{w}^T\mathbf{x}+b$.
- **Logistic regression:** sigmoid of a linear function gives P(class = 1).

### Important formulas

- $\beta_1=S_{xy}/S_{xx}$; $\beta_0=\bar{y}-\beta_1\bar{x}$
- $\boldsymbol\beta=(X^TX)^{-1}X^T\mathbf{y}$
- $\theta_j:=\theta_j-\alpha\,\partial J/\partial\theta_j$
- $R^2=1-SSE/SST$
- $\sigma(z)=1/(1+e^{-z})$; $\sigma'=\sigma(1-\sigma)$
- Log loss: $-\frac{1}{m}\sum[y\ln p+(1-y)\ln(1-p)]$; gradient $=(p-y)x$

### Important diagrams

Regression line with residuals; gradient descent on a bowl and learning-rate effect; GD flowchart; linear decision boundary; sigmoid curve; logistic regression as a neuron.

### Important algorithms

Batch gradient descent for linear regression; logistic regression training loop.

### Quick revision points

- The least-squares line always passes through $(\bar{x},\bar{y})$; the residuals sum to zero.
- The linear-regression cost is convex → gradient descent reaches the global minimum.
- Update all parameters **simultaneously**; scale features before gradient descent.
- Logistic regression: p ≥ 0.5 ⇔ z ≥ 0; the boundary is linear.
- Logistic regression's gradient has the same form as linear regression's, with p in place of ŷ.
- Linear classifiers cannot solve XOR.

### Common mistakes to avoid

- Calling logistic regression a regression (prediction) method — it classifies.
- Using squared error as the cost for logistic regression (use log loss).
- Forgetting the intercept column of ones in the design matrix.
- Updating w and b one after the other with updated values (must be simultaneous).
- Writing $\beta_1=S_{xx}/S_{xy}$ (inverted).
- Using a very large α and not noticing divergence.
- Not showing the table of deviations when solving numericals.

---

## 10. Final Syllabus Checklist

| # | Syllabus Topic | Covered |
|---|---|---|
| 1 | Simple Linear Regression | ✅ (2.1) |
| 2 | Multiple Linear Regression | ✅ (2.2) |
| 3 | Least Square | ✅ (2.3) |
| 4 | Gradient Descent | ✅ (2.4) |
| 5 | Linear Classification | ✅ (2.5) |
| 6 | Logistic Regression | ✅ (2.6) |

**All topics of Unit 3 are covered.**
