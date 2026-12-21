# Unit 5 – Ensemble Learning

> **Syllabus:** Bagging · Boosting · DECORATE · Active Learning with Ensembles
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

A single model can be inaccurate, unstable or biased. **Ensemble learning** combines the predictions of **several models (base learners)** so that the combined model is usually **more accurate and more robust** than any single member — like asking a committee of experts instead of one person.

**Why it matters:** Ensembles (Random Forest, AdaBoost, Gradient Boosting) are among the most successful practical ML methods. They directly address the **overfitting and instability of decision trees** (Unit 4) and the **bias–variance trade-off**.

**Overview of topics**

| Topic | One-line summary |
|---|---|
| Bagging | Train models in parallel on bootstrap samples; vote or average (reduces variance) |
| Boosting | Train models sequentially, each focusing on earlier mistakes (reduces bias) |
| DECORATE | Builds a **diverse** ensemble by adding artificial, oppositely labelled examples |
| Active learning with ensembles | A committee of models chooses which unlabelled examples to label next |

---

## 2. Detailed Theory

### 2.0 Background – Ensemble Learning (needed for all four topics)

**Definition:** *Ensemble learning is a technique in which multiple learners (base models) are trained for the same problem and their outputs are combined to produce a single, better prediction.*

**Why do ensembles work?**
1. **Statistical:** many different hypotheses fit the limited data equally well; averaging them reduces the risk of picking a wrong one.
2. **Computational:** local search (e.g., greedy trees, gradient descent) may get stuck; several starting points give a better overall approximation.
3. **Representational:** the true function may not be representable by one model, but a combination can approximate it.

**Conditions for a good ensemble:** (i) each base learner is **better than random guessing** (error < 0.5), and (ii) the learners are **diverse** (make different errors). Identical models give no benefit.

**Combining methods:** *majority (plurality) voting* and *averaging* for equal weights; *weighted voting* when models differ in reliability; *averaging probabilities* for soft voting.

**Source of diversity:** different training subsets (bagging), different example weights (boosting), different features (random subspace/Random Forest), different algorithms, or artificially created data (DECORATE).

**Bias–variance view:** Expected error = Bias² + Variance + Noise. **Bagging mainly reduces variance**; **boosting mainly reduces bias** (and some variance).

---

### 2.1 Bagging (Bootstrap Aggregating)

**Definition:** *Bagging trains several base learners **independently and in parallel**, each on a different **bootstrap sample** (random sample with replacement) of the training set, and combines their predictions by **majority voting** (classification) or **averaging** (regression).* (Breiman, 1996)

**Algorithm**
1. For t = 1 to T: draw a bootstrap sample $D_t$ of size n from the training set D (sampling **with replacement**).
2. Train a base learner $h_t$ on $D_t$.
3. **Predict:** classification → $H(x)=\text{majority vote of }h_1(x),\dots,h_T(x)$; regression → $H(x)=\frac{1}{T}\sum h_t(x)$.

**Key properties**
- **Bootstrap sample:** about **63.2%** of the distinct training examples appear in each sample (some repeated); the remaining ≈ **36.8%** are **out-of-bag (OOB)**.
- **OOB estimate:** each model is tested on its OOB examples, giving a free, unbiased estimate of generalisation error without a separate validation set.
- **Reduces variance**; works best with **unstable learners** (small data change → big model change) such as **decision trees** and neural networks. It gives little gain for stable learners (e.g., linear regression, KNN).
- Models are independent → **easy to parallelise**.
- Does not increase bias much; rarely overfits as T grows.

**Random Forest** = bagging of decision trees **plus random feature selection at each split** (typically $\sqrt{p}$ of the p features), which further decorrelates the trees.

**Advantages:** reduces overfitting, robust to noise and outliers, parallel, gives OOB error. **Disadvantages:** less interpretable than a single tree, more memory and time, little help for biased (underfitting) models.

---

### 2.2 Boosting

**Definition:** *Boosting is an ensemble method that builds a **strong learner** from many **weak learners** trained **sequentially**; each new learner concentrates on the examples that the previous learners got wrong, and the final prediction is a **weighted vote** of all learners.*

A **weak learner** is one only slightly better than random guessing (error < 0.5), e.g., a **decision stump** (one-level tree).

**AdaBoost (Adaptive Boosting)** – Freund & Schapire (1995). For binary labels $y\in\{-1,+1\}$ and N training examples:

1. **Initialise** equal weights $w_i=1/N$.
2. **For t = 1 to T:**
   - Train weak learner $h_t$ on the training data using the weights $w_i$.
   - Weighted error: $\varepsilon_t=\sum_{i:\,h_t(x_i)\ne y_i}w_i$. If $\varepsilon_t\ge0.5$, stop.
   - Learner weight (importance): $\alpha_t=\tfrac12\ln\dfrac{1-\varepsilon_t}{\varepsilon_t}$.
   - **Update example weights:** $w_i\leftarrow\dfrac{w_i\,e^{-\alpha_ty_ih_t(x_i)}}{Z_t}$ ($Z_t$ normalises so the weights sum to 1). Misclassified examples get **larger** weights; correct ones get **smaller** weights.
3. **Final classifier:** $H(x)=\operatorname{sign}\!\Big(\sum_{t=1}^{T}\alpha_t\,h_t(x)\Big)$.

**Key properties**
- Accurate learners get a **large α** (more say in the vote); a learner with ε = 0.5 gets α = 0.
- Mainly reduces **bias**, converting weak learners into a strong one; training error falls exponentially fast.
- **Sequential** → cannot be parallelised.
- **Sensitive to noisy data and outliers** (their weights keep growing).
- Variants: **Gradient Boosting**, **XGBoost** (fit new learners to the residual errors of the current ensemble).
- Implementation of weighting: *reweighting* (learner accepts weights) or *resampling* (sample data according to weights).

**Advantages:** high accuracy, few parameters to tune, works with simple learners. **Disadvantages:** sensitive to noise, sequential/slow, risk of overfitting with noisy data.

---

### 2.3 DECORATE

**Full form:** **D**iverse **E**nsemble **C**reation by **O**ppositional **R**elabeling of **A**rtificial **T**raining **E**xamples (Melville & Mooney, 2003).

**Motivation:** a good ensemble needs *diverse* members that are still *accurate*. Bagging and boosting get diversity by manipulating the training data, but this is weak when the **training set is small**. DECORATE creates diversity **directly** by adding **artificial training examples** whose labels are deliberately chosen to **disagree with the current ensemble**.

**Algorithm (steps)**
1. Train the first classifier $C_1$ on the original training set T; ensemble $C^*=\{C_1\}$; compute the ensemble error $\varepsilon$ on T.
2. Repeat until the ensemble has the desired size ($C_{size}$) or the maximum number of iterations ($I_{max}$) is reached:
   1. **Generate artificial examples** ($R_{size}$ = a fraction, e.g., 50%, of |T|): attribute values are drawn from a distribution that approximates the training data — for **numeric** attributes a Gaussian (mean and standard deviation from T); for **nominal** attributes values are sampled according to their (smoothed) frequencies.
   2. **Oppositional relabeling:** compute the ensemble's class-probability distribution $P_{ens}(c\mid x)$ for each artificial example and assign a label with probability **inversely proportional** to it:
      $$P(\text{label}=c)=\frac{1/P_{ens}(c\mid x)}{\sum_{c'}1/P_{ens}(c'\mid x)}$$
      Thus the label is likely to be the one the ensemble considers *unlikely*.
   3. **Train** a new classifier $C'$ on $T\cup$ (artificial examples).
   4. Add $C'$ to the ensemble and recompute the ensemble error $\varepsilon'$ on T.
   5. **If $\varepsilon'>\varepsilon$ → reject $C'$** (remove it); otherwise accept it and set $\varepsilon=\varepsilon'$.
   6. Remove the artificial examples before the next iteration.
3. **Prediction:** average the class-probability distributions of all members, $P_{ens}(c\mid x)=\frac{1}{|C^*|}\sum_iP_i(c\mid x)$, and output $\arg\max_cP_{ens}(c\mid x)$.

**Why it works:** the new classifier must fit the real data (so it stays **accurate**) but is also trained to *disagree* with the ensemble on the artificial region (so it becomes **different/diverse**). The rejection step prevents a member that harms ensemble accuracy.

**Characteristics:** any base learner can be used (usually decision trees); particularly useful for **small training sets**; ensemble size may be smaller than C_size if many candidates are rejected.

---

### 2.4 Active Learning with Ensembles

**Active learning – definition:** *Active learning is a form of supervised learning in which the learner **chooses which unlabelled examples to be labelled** by an oracle (human expert), so that high accuracy is reached with as few labelled examples as possible.* It is useful when unlabelled data is plentiful but **labelling is expensive** (medical images, speech, text).

**Scenarios:** *pool-based* (choose from a large pool of unlabelled data — most common), *stream-based* (decide for each incoming example), *query synthesis* (learner creates its own queries).

**Active-learning loop**
1. Train a model on a small labelled set L.
2. Score every unlabelled example in the pool U by an **informativeness (uncertainty) measure**.
3. Select the most informative example(s), ask the oracle for the label(s), and add them to L.
4. Retrain; repeat until the labelling budget is exhausted or accuracy is satisfactory.

**Query-by-Committee (QBC) – role of ensembles:** keep a **committee (ensemble) of models** trained on the current labelled data. The examples on which the committee members **disagree most** are the most informative, because labelling them removes the most uncertainty. Disagreement is measured by:

- **Vote entropy:** $VE(x)=-\sum_c\frac{V(c)}{C}\log\frac{V(c)}{C}$, where V(c) = number of committee votes for class c and C = committee size.
- **Margin / probability-based uncertainty** (using averaged class probabilities, e.g., the difference between the two most probable classes — a small margin = high uncertainty).

**Creating the committee:**
| Method | Committee built by |
|---|---|
| Query-by-Bagging | Bagging (bootstrap samples of the labelled data) |
| Query-by-Boosting | Boosting |
| **ACTIVE-DECORATE** | **DECORATE** ensemble — queries the examples the diverse ensemble is least certain about |

**Why ensembles suit active learning:** the committee gives a natural estimate of uncertainty, and a **diverse** committee covers more of the possible hypotheses. At the start only a few labelled examples exist, where bagging/boosting committees lack diversity; **DECORATE produces diverse members even from tiny datasets**, so ACTIVE-DECORATE is effective in this regime.

**Advantages:** fewer labels needed → lower cost, faster learning curve. **Disadvantages:** repeated retraining is expensive; the selected examples can be outliers/noisy; the oracle must be available.

---

## 3. Mathematical Formulas and Derivations

### 3.1 Key formulas

| Formula | Symbols | Purpose |
|---|---|---|
| $E_{ens}=\sum_{k>T/2}\binom{T}{k}\varepsilon^k(1-\varepsilon)^{T-k}$ | T independent classifiers, error ε each | Error of majority vote |
| $P(\text{in bootstrap})=1-(1-\tfrac1n)^n\to1-e^{-1}\approx0.632$ | n = training size | Bootstrap coverage |
| $Var(\bar{h})=\rho\sigma^2+\dfrac{1-\rho}{T}\sigma^2$ | σ² = variance of one model, ρ = correlation | Variance of the average |
| $\varepsilon_t=\sum_{h_t(x_i)\ne y_i}w_i$ | $w_i$ = example weight | AdaBoost weighted error |
| $\alpha_t=\tfrac12\ln\frac{1-\varepsilon_t}{\varepsilon_t}$ | | Importance of learner t |
| $w_i\leftarrow w_ie^{-\alpha_ty_ih_t(x_i)}/Z_t$ | $Z_t$ = normaliser | Weight update |
| $H(x)=\operatorname{sign}(\sum\alpha_th_t(x))$ | | Final AdaBoost classifier |
| $Err_{train}\le\prod_tZ_t\le e^{-2\sum_t\gamma_t^2}$, $\gamma_t=\tfrac12-\varepsilon_t$ | | Training-error bound |
| $P(c)=\dfrac{1/P_{ens}(c\mid x)}{\sum_{c'}1/P_{ens}(c'\mid x)}$ | | DECORATE label probability |
| $VE(x)=-\sum_c\frac{V(c)}{C}\log\frac{V(c)}{C}$ | | QBC disagreement |

### 3.2 Why majority voting helps (independent classifiers)

If each of T independent classifiers has error ε < 0.5, the majority vote is wrong only when **more than half** of them are wrong, which has binomial probability $E_{ens}=\sum_{k>T/2}\binom{T}{k}\varepsilon^k(1-\varepsilon)^{T-k}$. For ε = 0.3: T = 1 → 0.30; T = 3 → 0.216; T = 5 → 0.163 (Example 3) — it **decreases as T grows**, but only if ε < 0.5 and the models are diverse (independent).

### 3.3 Derivation: 63.2% of examples appear in a bootstrap sample

In one draw an example is *not* picked with probability $1-\frac1n$. In n draws (with replacement, independent), it is never picked with probability $\left(1-\frac1n\right)^n$. As $n\to\infty$, $\left(1-\frac1n\right)^n\to e^{-1}\approx0.368$. Hence the probability that an example **is** in the sample is $1-0.368=\mathbf{0.632}$, and ≈ 36.8% are out-of-bag. ∎ (For n = 10: $0.9^{10}=0.349$ absent → 0.651 present.)

### 3.4 Derivation: variance reduction by averaging (why bagging works)

Let T models have predictions with equal variance σ² and pairwise correlation ρ (covariance = ρσ², see Unit 2). For the average $\bar{h}=\frac1T\sum h_t$:

$$Var(\bar h)=\frac{1}{T^2}\Big[T\sigma^2+T(T-1)\rho\sigma^2\Big]=\frac{\sigma^2}{T}+\frac{(T-1)}{T}\rho\sigma^2=\rho\sigma^2+\frac{1-\rho}{T}\sigma^2$$

- If models are **independent (ρ = 0):** $Var=\sigma^2/T$ → reduces by factor T.
- If **identical (ρ = 1):** $Var=\sigma^2$ → no gain.
- As $T\to\infty$, the variance tends to $\rho\sigma^2$, so **lower correlation (more diversity) gives larger gains** — the reason Random Forest randomises features. ∎

### 3.5 Derivation: AdaBoost learner weight α

AdaBoost minimises the exponential loss. For one round the normaliser is

$$Z(\alpha)=\sum_iw_ie^{-\alpha y_ih(x_i)}=(1-\varepsilon)e^{-\alpha}+\varepsilon e^{\alpha}$$

(correct examples have total weight 1 − ε, wrong ones ε). Set $\dfrac{dZ}{d\alpha}=-(1-\varepsilon)e^{-\alpha}+\varepsilon e^{\alpha}=0$:

$$e^{2\alpha}=\frac{1-\varepsilon}{\varepsilon}\;\Rightarrow\;\boxed{\alpha=\tfrac12\ln\frac{1-\varepsilon}{\varepsilon}}$$

Substituting back: $Z_{min}=2\sqrt{\varepsilon(1-\varepsilon)}$. ∎

**Consequence:** after the update, the total weight on the misclassified examples becomes exactly **0.5** (and 0.5 on the correct ones), so the next learner must do better than chance on the previously mistaken examples. Writing ε = ½ − γ, $Z=\sqrt{1-4\gamma^2}\le e^{-2\gamma^2}$, hence training error $\le e^{-2\sum\gamma_t^2}$, which falls **exponentially** as long as each learner is even slightly better than chance.

### 3.6 Vote entropy (QBC)

For a committee of C members, $V(c)/C$ is the fraction voting for class c. Unanimous votes → VE = 0 (no disagreement); an even split → maximum VE. The example with the **highest VE** is queried.

---

## 4. Diagrams and Visual Representations

### 4.1 General ensemble idea

```
              Training data
                   |
     +-------------+-------------+
     |             |             |
  Model 1       Model 2  ...  Model T       (base learners)
     |             |             |
   pred 1        pred 2        pred T
     \             |             /
      +----> Combine (vote / average) <----+
                   |
            Final prediction
```

### 4.2 Bagging

```mermaid
flowchart TD
    D[Training set D] --> B1[Bootstrap sample 1]
    D --> B2[Bootstrap sample 2]
    D --> B3[Bootstrap sample T]
    B1 --> M1[Model h1]
    B2 --> M2[Model h2]
    B3 --> M3[Model hT]
    M1 --> V[Majority vote or average]
    M2 --> V
    M3 --> V
    V --> P[Final prediction]
```

*(models are trained independently, i.e., in parallel)*

### 4.3 Boosting (sequential)

```
 Data (equal weights) --> [Learner 1] --error--> increase weights of mistakes
                                                        |
        Data (re-weighted) --> [Learner 2] --error--> increase weights of mistakes
                                                        |
                    Data (re-weighted) --> [Learner 3] ... --> [Learner T]

 Final:  H(x) = sign( a1*h1(x) + a2*h2(x) + ... + aT*hT(x) )     (a = alpha, learner weight)
```

### 4.4 AdaBoost weight update (illustration)

```
 Round 1:   o  o  o  X  o  o  X  o  X  o      (X = misclassified, all weights = 0.1)
                       |        |     |
 Round 2:   .  .  .  [X] .  .  [X] .  [X] .   (X examples now drawn larger:
                                                weight 0.167 each, others 0.071)
```

### 4.5 DECORATE flowchart

```mermaid
flowchart TD
    A[Train C1 on training set T; ensemble = C1; compute error e] --> B{Ensemble size reached or max iterations?}
    B -- Yes --> Z[Final ensemble: average class probabilities]
    B -- No --> C[Generate artificial examples from training-data distribution]
    C --> D[Label them oppositely: P of label inversely proportional to ensemble probability]
    D --> E[Train new classifier C' on T plus artificial examples]
    E --> F[Add C' to ensemble and compute new error e']
    F --> G{e' greater than e?}
    G -- Yes --> H[Reject C']
    G -- No --> I[Accept C'; set e = e']
    H --> B
    I --> B
```

### 4.6 Active learning loop

```mermaid
flowchart LR
    L[Small labelled set L] --> T[Train model or committee]
    T --> S[Score unlabelled pool U by uncertainty or disagreement]
    S --> Q[Select most informative example]
    Q --> O[Oracle labels it]
    O --> L
```

### 4.7 Query-by-Committee

```
 Unlabelled example x
        |
   +----+----+----+----+
   |    |    |    |    |
  M1   M2   M3   M4   M5      (committee trained on current labelled data)
   A    A    B    B    A      votes:  A = 3, B = 2   -> high disagreement
        \   |   /
   Disagreement (vote entropy) = 0.971   --> good candidate to send to the oracle
```

---

## 5. Solved Examples

### Example 1 – Bagging: bootstrap sample and voting

**Problem:** Training set has 8 examples numbered 1–8. A bootstrap sample (size 8) is drawn: [2, 5, 5, 1, 8, 3, 3, 3]. Find the distinct examples, out-of-bag examples, and the ensemble prediction if five trees predict A, B, A, A, B.

**Solution:**
- Distinct examples in the sample = {1, 2, 3, 5, 8} → 5 of 8 = 62.5% (close to the theoretical 63.2%).
- Out-of-bag = {4, 6, 7} (37.5%); this tree is evaluated on these for the OOB error.
- Votes: A = 3, B = 2 → **final prediction = A** (majority).
- For regression with tree outputs 10, 12, 14 → average = **12**.

### Example 2 – AdaBoost: one round of weight updating

**Problem:** 10 examples with initial weights 0.1 each. Weak learner 1 misclassifies 3 of them. Find ε₁, α₁ and the new weights.

**Solution:**
- $\varepsilon_1=3\times0.1=0.3$
- $\alpha_1=\tfrac12\ln\frac{0.7}{0.3}=\tfrac12\ln2.333=\tfrac12(0.847)=\mathbf{0.424}$
- Misclassified: multiply by $e^{\alpha}=e^{0.424}=1.528$ → 0.1528 each; correct: multiply by $e^{-\alpha}=0.655$ → 0.0655 each.
- Sum before normalising: 3(0.1528) + 7(0.0655) = 0.4583 + 0.4583 = 0.9165 = $Z_1$ (equals $2\sqrt{0.3\times0.7}=0.9165$ ✔).
- **Normalised weights:** misclassified 0.1528/0.9165 = **0.167** (each); correct 0.0655/0.9165 = **0.071** (each).
- Check: 3(0.167) + 7(0.071) = 0.5 + 0.5 = 1 ✔. The three hard examples now carry **half of the total weight**.

### Example 3 – Final AdaBoost prediction (weighted vote)

**Problem:** Three weak learners with errors ε = 0.3, 0.21, 0.4 predict +1, −1, +1 for a test point. Find the ensemble output.

**Solution:**
- $\alpha_1=\tfrac12\ln\frac{0.7}{0.3}=0.424$; $\alpha_2=\tfrac12\ln\frac{0.79}{0.21}=\tfrac12(1.325)=0.663$; $\alpha_3=\tfrac12\ln\frac{0.6}{0.4}=\tfrac12(0.405)=0.203$.
- Weighted sum $=0.424(+1)+0.663(-1)+0.203(+1)=-0.036$ → sign = **−1**.
- A simple majority vote would give +1 (two votes out of three), but the **weighted vote** gives −1 because learner 2 is much more reliable.

### Example 4 – Why majority voting reduces error

**Problem:** Each of T independent classifiers has error 0.3. Find the majority-vote error for T = 3 and T = 5.

**Solution:**
- T = 3 (wrong if ≥ 2 wrong): $3(0.3)^2(0.7)+(0.3)^3=0.189+0.027=\mathbf{0.216}$
- T = 5 (wrong if ≥ 3 wrong): $10(0.3)^3(0.7)^2+5(0.3)^4(0.7)+(0.3)^5=0.1323+0.0284+0.0024=\mathbf{0.163}$
- Error falls from 0.30 (single) → 0.216 → 0.163 as members are added.

### Example 5 – DECORATE oppositional labelling

**Problem:** For an artificial example x the current ensemble gives $P_{ens}(A)=0.8$, $P_{ens}(B)=0.2$. Find the probability with which each label is assigned.

**Solution:** Inverse probabilities: $1/0.8=1.25$, $1/0.2=5$; sum = 6.25.
- $P(\text{label}=A)=1.25/6.25=\mathbf{0.2}$
- $P(\text{label}=B)=5/6.25=\mathbf{0.8}$

The ensemble believes x is class A, but the artificial example is labelled **B with 80% probability** — opposite to the ensemble. A new classifier trained on this data will therefore disagree with the ensemble there (diversity).

### Example 6 – Query-by-Committee with vote entropy

**Problem:** A committee of 4 classifiers votes on three unlabelled examples (classes A/B): x₁: 4A–0B; x₂: 2A–2B; x₃: 3A–1B. Which example should be queried?

**Solution:** (log base 2)
- $VE(x_1)=-(1\log_21)=\mathbf{0}$
- $VE(x_2)=-(0.5\log_20.5+0.5\log_20.5)=\mathbf{1}$
- $VE(x_3)=-(0.75\log_20.75+0.25\log_20.25)=0.311+0.5=\mathbf{0.811}$

**Query x₂** — the committee disagrees most, so its label is the most informative.

---

## 6. Algorithms and Python Implementation

### 6.1 Bagging (pseudocode)

```
Bagging(D, T, LearningAlgorithm)
  for t = 1 to T:
      Dt <- bootstrap sample of D (n examples drawn with replacement)
      ht <- LearningAlgorithm(Dt)
  Classification: H(x) = majority vote of h1(x) ... hT(x)
  Regression    : H(x) = (1/T) * sum ht(x)
```

**Dry run:** see Example 1. **Complexity:** T × (cost of one base learner); training is parallelisable; prediction cost = T × single-model prediction.

### 6.2 AdaBoost (pseudocode)

```
AdaBoost(D = {(xi, yi)}, T)          yi in {-1, +1}
  wi <- 1/N for all i
  for t = 1 to T:
      ht  <- train weak learner on D using weights w
      eps <- sum of wi where ht(xi) != yi
      if eps >= 0.5: stop
      alpha_t <- 0.5 * ln((1 - eps) / eps)
      wi <- wi * exp(-alpha_t * yi * ht(xi));  normalise so sum(wi) = 1
  H(x) = sign( sum alpha_t * ht(x) )
```

**Dry run:** see Examples 2 and 3. **Complexity:** T × (weak-learner cost) — sequential.

### 6.3 DECORATE (pseudocode)

```
DECORATE(T, Csize, Imax, Rsize)
  C* <- { C1 trained on T };  e <- error of C* on T
  i <- 1 ; trials <- 1
  while |C*| < Csize and trials <= Imax:
      R  <- Rsize*|T| artificial examples (attribute values from training-data distribution)
      label each x in R with class c with prob  (1/Pens(c|x)) / sum_c' (1/Pens(c'|x))
      C' <- train on T union R
      C* <- C* union {C'};  e' <- error of C* on T
      if e' <= e: e <- e' ; i <- i + 1       (accept)
      else:       C* <- C* - {C'}            (reject)
      trials <- trials + 1
  Predict: Pens(c|x) = average of Pi(c|x) over C*;  output argmax_c Pens(c|x)
```

**Dry run:** see Example 5 for the labelling step.

### 6.4 Query-by-Committee loop (pseudocode)

```
L <- small labelled set ;  U <- unlabelled pool
repeat until budget exhausted:
    build committee M1..MC from L (bagging / boosting / DECORATE)
    for each x in U: score(x) <- vote_entropy(x)
    x* <- argmax score(x) ;  y* <- Oracle(x*)
    L <- L + {(x*, y*)} ;  U <- U - {x*}
```

### 6.5 Python – bagging, Random Forest and AdaBoost (scikit-learn)

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)

tree = DecisionTreeClassifier(random_state=0).fit(X_tr, y_tr)

bag = BaggingClassifier(estimator=DecisionTreeClassifier(),   # 'base_estimator' in older versions
                        n_estimators=50, oob_score=True, random_state=0).fit(X_tr, y_tr)

rf  = RandomForestClassifier(n_estimators=100, random_state=0).fit(X_tr, y_tr)

ada = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1),   # decision stumps
                         n_estimators=50, random_state=0).fit(X_tr, y_tr)

for name, m in [("Single tree", tree), ("Bagging", bag), ("Random Forest", rf), ("AdaBoost", ada)]:
    print(name, m.score(X_te, y_te))
print("Bagging OOB score:", bag.oob_score_)
```

### 6.6 Python – one AdaBoost weight update and vote entropy from scratch

```python
import numpy as np

# One AdaBoost round (Example 2)
w = np.full(10, 0.1)
wrong = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=bool)   # 3 misclassified
eps = w[wrong].sum()                                            # 0.3
alpha = 0.5 * np.log((1 - eps) / eps)                           # about 0.424
w = w * np.exp(np.where(wrong, alpha, -alpha))
w = w / w.sum()
print(eps, alpha, w)           # wrong -> about 0.167, correct -> about 0.071

# Vote entropy for Query-by-Committee (Example 6)
def vote_entropy(votes):
    p = np.array(votes) / sum(votes)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))

print(vote_entropy([4, 0]), vote_entropy([2, 2]), vote_entropy([3, 1]))   # 0, 1, about 0.811
```

*(Run these on your machine to confirm the outputs; accuracy values depend on the dataset split.)*

---

## 7. Comparison Tables

### 7.1 Bagging vs Boosting

| Basis | Bagging | Boosting |
|---|---|---|
| Training | **Parallel**, independent models | **Sequential**, each depends on previous |
| Data for each model | Bootstrap sample (random) | Re-weighted data focusing on errors |
| Combination | Equal-weight vote / average | **Weighted** vote (by α) |
| Main effect | Reduces **variance** | Reduces **bias** (and variance) |
| Base learners | Strong, unstable (deep trees) | Weak (stumps) |
| Noise / outliers | Robust | Sensitive |
| Overfitting | Rare | Possible with noisy data |
| Examples | Bagging, Random Forest | AdaBoost, Gradient Boosting |

### 7.2 Bagging vs Boosting vs DECORATE

| Basis | Bagging | Boosting | DECORATE |
|---|---|---|---|
| Source of diversity | Bootstrap samples | Example re-weighting | **Artificial examples with opposite labels** |
| Uses artificial data | No | No | **Yes** |
| Rejection of members | No | Stops if ε ≥ 0.5 | Rejects a member that raises ensemble error |
| Best when | Unstable learners | Weak learners, clean data | **Small training sets** |
| Combination | Vote / average | Weighted vote | Average of class probabilities |

### 7.3 Random Forest vs Bagging of trees

| Basis | Bagged trees | Random Forest |
|---|---|---|
| Samples | Bootstrap | Bootstrap |
| Features at each split | All | Random subset |
| Correlation between trees | Higher | Lower (larger variance reduction) |

### 7.4 Passive vs Active learning

| Basis | Passive | Active |
|---|---|---|
| Choice of labelled data | Random / given | Learner selects informative examples |
| Labelling cost | High | Lower |
| Needs oracle during training | No | Yes |

### 7.5 Single model vs Ensemble

| Basis | Single model | Ensemble |
|---|---|---|
| Accuracy / stability | Lower / unstable | Higher / stable |
| Interpretability | High | Low |
| Training/prediction cost | Low | High |

---

## 8. Exam Questions and Answers

### 2-Mark Questions

**Q1. What is ensemble learning?**
Combining the predictions of several base learners to obtain a more accurate and stable prediction than any single learner.

**Q2. What is a bootstrap sample?**
A random sample of size n drawn **with replacement** from a training set of n examples; it contains about 63.2% of the distinct examples.

**Q3. What are out-of-bag (OOB) examples?**
The ≈ 36.8% of training examples not present in a particular bootstrap sample; used to estimate the generalisation error without a separate validation set.

**Q4. What is a weak learner?**
A classifier only slightly better than random guessing (error < 0.5), e.g., a decision stump.

**Q5. Write the formula for the learner weight α in AdaBoost.**
$\alpha_t=\frac12\ln\frac{1-\varepsilon_t}{\varepsilon_t}$, where $\varepsilon_t$ is the weighted error of learner t.

**Q6. Expand DECORATE.**
Diverse Ensemble Creation by Oppositional Relabeling of Artificial Training Examples.

**Q7. What is active learning?**
Learning in which the learner chooses which unlabelled examples should be labelled by an oracle, to reach high accuracy with fewer labels.

**Q8. What is Query-by-Committee?**
An active-learning strategy where a committee of models is trained and the unlabelled example on which the members disagree most is selected for labelling.

**Q9. Which type of learners benefit most from bagging?**
Unstable, high-variance learners such as decision trees and neural networks.

---

### 5-Mark Questions

**Q1. Explain the bagging technique with an algorithm. Why does it reduce variance?**
*Answer:* Definition → algorithm (Section 2.1/6.1) with diagram 4.2 → 63.2% bootstrap property and OOB estimate → variance formula $\rho\sigma^2+\frac{1-\rho}{T}\sigma^2$ (3.4) → note on Random Forest.

**Q2. Explain the AdaBoost algorithm.**
*Answer:* Weak-learner idea → the 3 steps (initial weights, weighted error with α, weight update) → final weighted-vote classifier → diagram 4.3 → small example (Example 2: α = 0.424, new weights 0.167 / 0.071).

**Q3. Differentiate between bagging and boosting.**
*Answer:* Reproduce Table 7.1 with at least 6 rows (training, data, combination, bias/variance, noise sensitivity, examples).

**Q4. Explain the DECORATE algorithm.**
*Answer:* Motivation (diversity with small data) → steps (artificial data generation, oppositional labelling formula, train, accept/reject) → final probability averaging → flowchart 4.5 → Example 5.

**Q5. Explain how ensembles are used in active learning (Query-by-Committee).**
*Answer:* Active-learning loop (diagram 4.6) → committee and disagreement measure (vote entropy) → Example 6 → committees from bagging/boosting/DECORATE (ACTIVE-DECORATE) and why diversity matters with little labelled data.

---

### 10-Mark Questions

**Q1. What is ensemble learning? Explain bagging and boosting in detail with algorithms, examples and a comparison.**

*Answer outline:*
1. **Ensemble basics:** definition, why it works (statistical/computational/representational), conditions (accurate + diverse), combination methods (2.0).
2. **Bagging:** algorithm, bootstrap (63.2%), OOB, variance reduction, Random Forest (2.1, 3.3, 3.4).
3. **Boosting:** AdaBoost algorithm with formulas for ε, α and weight update; final classifier (2.2, 3.5).
4. **Numerical:** Example 2 (weights after one round) and Example 3 (weighted vote).
5. **Diagrams:** 4.1–4.4. **Table:** 7.1.

**Q2. Explain the DECORATE algorithm in detail. How does it create diversity and why is it useful for small training sets? Compare it with bagging and boosting.**

*Answer outline:*
1. Full form and motivation (diversity + accuracy).
2. Complete algorithm with the artificial-data generation (Gaussian for numeric, frequency for nominal), oppositional labelling formula, training, **accept/reject test**, prediction by probability averaging (2.3, 6.3).
3. **Flowchart** 4.5 and the numerical labelling Example 5 (labels B with 0.8 probability).
4. Why accuracy is preserved (real data T in every training set; rejection rule).
5. **Table 7.2** (comparison).

**Q3. What is active learning? Explain Query-by-Committee and how ensembles (bagging, boosting, DECORATE) are used to select examples to label.**

*Answer outline:*
1. Definition, motivation (labelling cost), scenarios (pool/stream/synthesis).
2. **Active-learning loop** — diagram 4.6, algorithm 6.4.
3. **QBC:** committee, disagreement via vote entropy $VE=-\sum\frac{V(c)}{C}\log\frac{V(c)}{C}$, diagram 4.7.
4. **Numerical:** Example 6 (VE = 0, 1, 0.811 → query x₂).
5. **Ensemble choices:** Query-by-Bagging, Query-by-Boosting, ACTIVE-DECORATE and why DECORATE helps when labelled data is tiny.
6. Advantages / disadvantages; Table 7.4.

---

### Numerical Questions

**N1.** Three independent classifiers, each with error 0.3, are combined by majority vote. Find the ensemble error.

*Solution:* wrong if at least 2 are wrong: $3(0.3)^2(0.7)+(0.3)^3=0.189+0.027=\mathbf{0.216}$.

**N2.** In an AdaBoost round with 10 examples (weight 0.1 each), the weak learner misclassifies 2 examples. Find ε, α and the normalised new weights.

*Solution:* ε = 0.2; $\alpha=\frac12\ln\frac{0.8}{0.2}=\frac12\ln4=\mathbf{0.693}$. Misclassified: 0.1 × $e^{0.693}$ = 0.1 × 2 = 0.2; correct: 0.1 × 0.5 = 0.05. Sum = 2(0.2) + 8(0.05) = 0.8. Normalised: misclassified 0.2/0.8 = **0.25** each; correct 0.05/0.8 = **0.0625** each (total = 0.5 + 0.5 = 1 ✔).

**N3.** What is the probability that a particular example does **not** appear in a bootstrap sample of size 10? What if n is very large?

*Solution:* $(1-\frac1{10})^{10}=0.9^{10}=\mathbf{0.349}$ (so present with probability 0.651). For large n: $e^{-1}=\mathbf{0.368}$ (present = 0.632).

**N4.** A committee of 5 votes 3 for class A and 2 for class B on an example. Find the vote entropy.

*Solution:* $-(0.6\log_20.6+0.4\log_20.4)=0.442+0.529=\mathbf{0.971}$.

**N5.** In DECORATE an ensemble gives $P(A,B,C)=(0.5,0.3,0.2)$ for an artificial example. Find the label probabilities.

*Solution:* inverses 2, 3.333, 5; sum = 10.333. $P(A)=2/10.333=\mathbf{0.194}$; $P(B)=3.333/10.333=\mathbf{0.323}$; $P(C)=5/10.333=\mathbf{0.484}$ (sum = 1 ✔). The least likely class (C) is most likely to be the assigned label.

**N6.** Ten models each have prediction variance σ² = 4 and pairwise correlation ρ = 0.3. Find the variance of their average. Compare with independent models.

*Solution:* $Var=\rho\sigma^2+\frac{1-\rho}{T}\sigma^2=0.3(4)+\frac{0.7}{10}(4)=1.2+0.28=\mathbf{1.48}$. For independent models: $4/10=0.4$. Correlation limits the gain (as T → ∞ the variance only falls to 1.2).

**N7.** Three AdaBoost learners have α = 0.8, 0.5, 0.3 and predict +1, −1, −1. Find H(x).

*Solution:* $0.8(+1)+0.5(-1)+0.3(-1)=0.8-0.8=0$ → sum is exactly 0 (tie). With a tie the sign is undefined; in practice a tie-break rule (e.g., choose the class of the most accurate learner, +1) is used.

---

## 9. Unit Revision

### Important definitions

- **Ensemble learning:** combining several models to get a better prediction.
- **Bagging:** parallel models on bootstrap samples, combined by vote/average.
- **Boosting:** sequential weak learners focusing on previous errors, combined by weighted vote.
- **DECORATE:** diverse ensemble built by adding oppositely labelled artificial examples.
- **Active learning:** the learner selects which examples to label. **QBC:** query the example with maximum committee disagreement.

### Important formulas

- Bootstrap coverage ≈ 1 − 1/e = 0.632
- $Var(\bar h)=\rho\sigma^2+\frac{1-\rho}{T}\sigma^2$
- $\varepsilon_t=\sum_{wrong}w_i$; $\alpha_t=\frac12\ln\frac{1-\varepsilon_t}{\varepsilon_t}$; $w_i\leftarrow w_ie^{-\alpha_ty_ih_t(x_i)}/Z_t$
- $H(x)=\operatorname{sign}(\sum\alpha_th_t(x))$
- DECORATE: $P(c)\propto1/P_{ens}(c\mid x)$
- $VE(x)=-\sum\frac{V(c)}{C}\log\frac{V(c)}{C}$

### Important diagrams

General ensemble; bagging flow; boosting chain; DECORATE flowchart; active-learning loop; QBC committee.

### Important algorithms

Bagging, AdaBoost, DECORATE, Query-by-Committee.

### Quick revision points

- Ensemble works only if members are **better than chance** and **diverse**.
- **Bagging → variance ↓, parallel; Boosting → bias ↓, sequential, noise-sensitive.**
- AdaBoost: after each round the misclassified examples hold total weight 0.5.
- DECORATE: add artificial data, label *opposite* to the ensemble, **reject** a member if ensemble error increases.
- DECORATE is useful for **small** training sets and for creating committees in active learning (ACTIVE-DECORATE).
- QBC picks the example with the **highest disagreement** (vote entropy).

### Common mistakes to avoid

- Saying bagging is sequential or boosting is parallel (it is the reverse).
- Forgetting to **normalise** weights after the AdaBoost update.
- Using the plain majority vote for AdaBoost instead of the **α-weighted** vote.
- Sampling **without** replacement for bootstrap samples.
- Thinking DECORATE labels artificial data randomly or with the ensemble's own prediction — it uses the **inverse** probability.
- Confusing active learning (choosing what to label) with semi-supervised learning (using unlabelled data without asking).
- Not mentioning diversity as the key requirement of ensembles.

---

## 10. Final Syllabus Checklist

| # | Syllabus Topic | Covered |
|---|---|---|
| 1 | Bagging | ✅ (2.1) |
| 2 | Boosting | ✅ (2.2) |
| 3 | DECORATE | ✅ (2.3) |
| 4 | Active Learning with Ensembles | ✅ (2.4) |

*(Section 2.0 gives the ensemble-learning background required to understand these four topics.)*

**All topics of Unit 5 are covered.**
