# Unit 8 – Bayesian Learning

> **Syllabus:** Probability Theory and Bayes Rule · Naive Bayes Learning Algorithm · Parameter Smoothing · Generative vs Discriminative Training · Logistic Regression · Bayesian Networks · Markov Networks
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

**Bayesian learning** uses probability theory to learn from data: it starts with a **prior belief**, combines it with the **likelihood** of the observed data using Bayes rule, and produces an updated **posterior belief**. It treats learning as *reasoning under uncertainty*.

**Importance:** It gives principled classifiers (**Naive Bayes**), a way to model **dependencies between many variables compactly** (**Bayesian and Markov networks**), and a framework to compare learning methods (**generative vs discriminative**, which includes **logistic regression**). It builds directly on probability, joint distributions and Bayes theorem from Unit 2, and on logistic regression from Unit 3.

**Overview of topics**

| Topic | One-line summary |
|---|---|
| Probability theory and Bayes rule | Posterior ∝ likelihood × prior; MAP and ML hypotheses |
| Naive Bayes | Classifier assuming features are independent given the class |
| Parameter smoothing | Avoid zero probabilities (Laplace, m-estimate) |
| Generative vs discriminative | Model P(x, y) or model P(y \| x) directly |
| Logistic regression | Discriminative linear classifier; its link to Naive Bayes |
| Bayesian networks | Directed graph + conditional probability tables |
| Markov networks | Undirected graph + clique potentials |

---

## 2. Detailed Theory

### 2.1 Probability Theory and Bayes Rule

**Basic rules (revision of Unit 2)**

| Rule | Formula |
|---|---|
| Product rule | $P(A,B)=P(A\mid B)P(B)=P(B\mid A)P(A)$ |
| Sum / total probability | $P(B)=\sum_AP(B\mid A)P(A)$ |
| Chain rule | $P(x_1,\dots,x_n)=\prod_{i=1}^{n}P(x_i\mid x_1,\dots,x_{i-1})$ |
| Independence | $P(A,B)=P(A)P(B)$ |
| **Conditional independence** | $A\perp B\mid C \iff P(A\mid B,C)=P(A\mid C)$, i.e., $P(A,B\mid C)=P(A\mid C)P(B\mid C)$ |

**Bayes rule** (derived from the product rule, Unit 2 §3.2): for a hypothesis h and observed data D,

$$P(h\mid D)=\frac{P(D\mid h)\,P(h)}{P(D)}$$

| Term | Name | Meaning |
|---|---|---|
| $P(h)$ | **Prior** | Belief in h before seeing data |
| $P(D\mid h)$ | **Likelihood** | How well h explains the data |
| $P(D)$ | **Evidence** | Normalising constant (same for all h) |
| $P(h\mid D)$ | **Posterior** | Belief in h after seeing data |

**Bayesian learning idea:** the learner holds a probability distribution over hypotheses and **updates it as data arrives** (the posterior becomes the next prior).

**MAP and ML hypotheses**
- **Maximum A Posteriori (MAP):** the most probable hypothesis given the data:
  $$h_{MAP}=\arg\max_{h}P(h\mid D)=\arg\max_{h}P(D\mid h)\,P(h)$$ (P(D) can be dropped since it does not depend on h).
- **Maximum Likelihood (ML):** if all hypotheses are equally likely a priori, $h_{ML}=\arg\max_hP(D\mid h)$.

**Bayesian classification:** for classes c and feature vector x,
$$P(c\mid\mathbf{x})=\frac{P(\mathbf{x}\mid c)P(c)}{P(\mathbf{x})},\qquad\hat{c}=\arg\max_cP(\mathbf{x}\mid c)P(c)$$

**Bayes optimal classifier (idea):** the best possible classification combines the predictions of *all* hypotheses weighted by their posteriors; no other method can do better on average, but it is usually impractical. MAP and Naive Bayes are practical approximations.

**Advantages of the Bayesian approach:** combines prior knowledge with data, gives probabilities (not just labels), works well with small data, robust to noise. **Difficulty:** modelling the full joint $P(\mathbf{x}\mid c)$ needs exponentially many parameters (see 2.2).

---

### 2.2 Naive Bayes Learning Algorithm

**Definition:** *Naive Bayes is a probabilistic classifier based on Bayes rule that makes the "naive" assumption that all features are **conditionally independent given the class**.*

**Why the assumption?** With n Boolean features, the full class-conditional distribution $P(x_1,\dots,x_n\mid c)$ needs $2^n-1$ parameters per class. With conditional independence

$$P(x_1,\dots,x_n\mid c)=\prod_{i=1}^{n}P(x_i\mid c)$$

only **n parameters per class** are needed — learnable from small data.

**Classifier:**
$$\hat{c}=\arg\max_{c}\;P(c)\prod_{i=1}^{n}P(x_i\mid c)$$
In practice use logarithms to avoid numerical underflow: $\hat{c}=\arg\max_c\big[\log P(c)+\sum_i\log P(x_i\mid c)\big]$.

**Training (maximum-likelihood estimation = counting)**
- Class prior: $P(c)=N_c/N$.
- Discrete feature: $P(x_i=v\mid c)=\dfrac{\text{count}(x_i=v,\ c)}{N_c}$.

**Algorithm**
1. *Training:* compute the priors $P(c)$ and the conditional probabilities $P(x_i=v\mid c)$ from the counts.
2. *Prediction:* for a new instance, compute $P(c)\prod_iP(x_i\mid c)$ for every class; choose the largest. (Normalise the scores if posterior probabilities are needed.)

**Variants**

| Variant | Feature type | $P(x_i\mid c)$ |
|---|---|---|
| **Gaussian NB** | Continuous | Normal density $\mathcal{N}(x_i;\mu_{ic},\sigma_{ic}^2)$ with mean and variance estimated per class |
| **Multinomial NB** | Counts (word frequencies in text) | Probability of word w in class c, $\theta_{wc}$ |
| **Bernoulli NB** | Binary (word present / absent) | Bernoulli probability per feature |

**Complexity:** training O(N·n) (one pass over the data); prediction O(n·k) for k classes; memory O(n·k·values).

**Advantages:** very fast, simple, needs little training data, handles many features, works very well for **text classification and spam filtering**, naturally multi-class. **Disadvantages:** the independence assumption is rarely true (correlated features are double-counted); probability estimates are often poorly calibrated (over-confident); the **zero-frequency problem** (solved by smoothing, 2.3). Despite the "naive" assumption, the *ranking* of classes is often still correct, so classification accuracy is good.

---

### 2.3 Parameter Smoothing

**Zero-frequency problem:** if a feature value never appears with a class in the training data, MLE gives $P(x_i=v\mid c)=0$. Because the classifier **multiplies** probabilities, one zero makes the whole class score zero, whatever the other features say (Example 3). Small samples make this very common.

**Remedy – smoothing:** add **pseudo-counts** (imaginary observations) to the counts so that no probability is exactly zero.

| Method | Formula | Remarks |
|---|---|---|
| **Laplace (add-one) smoothing** | $P(x_i=v\mid c)=\dfrac{n_{ic}+1}{n_c+k}$ | k = number of possible values of the feature (for text: vocabulary size $\lvert V\rvert$) |
| **Add-α (Lidstone)** | $\dfrac{n_{ic}+\alpha}{n_c+\alpha k}$ | $0<\alpha\le1$; α = 1 is Laplace |
| **m-estimate** | $\dfrac{n_{ic}+m\,p}{n_c+m}$ | p = prior estimate of the probability (often $1/k$); m = "equivalent sample size" (confidence in the prior) |

Here $n_{ic}$ = number of class-c examples with $x_i=v$ and $n_c$ = number of class-c examples (or total word tokens in class c for text).

**Bayesian interpretation:** smoothing is the result of placing a **prior** on the parameters. Laplace smoothing is the **posterior mean under a uniform (Beta(1,1)/Dirichlet(1,…,1)) prior**; the m-estimate corresponds to a Dirichlet prior with mean p and strength m (derivation: Section 3.4).

**Effects:** probabilities are never 0 or 1; estimates shrink toward uniform — useful when data is small. With a lot of data the pseudo-counts matter less. Too large α over-smooths and loses information.

**Other cases:** smooth the class priors if a class is rare; for Gaussian NB add a small constant to variances to avoid zero variance; for text use log probabilities.

---

### 2.4 Generative vs Discriminative Training

Two ways of learning a classifier that predicts class y from features x:

**Generative models** learn the **joint distribution** $P(\mathbf{x},y)=P(\mathbf{x}\mid y)P(y)$ — i.e., a model of *how the data of each class is generated* — and classify with Bayes rule:
$$P(y\mid\mathbf{x})=\frac{P(\mathbf{x}\mid y)P(y)}{\sum_{y'}P(\mathbf{x}\mid y')P(y')}$$
Examples: **Naive Bayes**, Gaussian mixture models, Hidden Markov Models, **Bayesian networks**, LDA.

**Discriminative models** learn **directly** the conditional distribution $P(y\mid\mathbf{x})$ (or just the decision boundary), without modelling the distribution of x. Examples: **logistic regression**, SVM, neural networks, decision trees, conditional random fields.

**Parameter-estimation objective**
- Generative: maximise the **joint likelihood** $\prod_iP(\mathbf{x}_i,y_i)$ (counting / closed form for NB).
- Discriminative: maximise the **conditional likelihood** $\prod_iP(y_i\mid\mathbf{x}_i)$ (iterative optimisation such as gradient descent for logistic regression).

**Key differences**
- A generative model can **generate/simulate data**, handle **missing features** and **unlabelled data** more naturally, and incorporates prior knowledge; but if its assumptions (e.g., independence) are wrong, accuracy is limited.
- A discriminative model makes fewer assumptions about x and usually has **lower error with plenty of data**, because it spends its capacity only on the boundary that matters for classification.
- With **little data** the generative model (e.g., Naive Bayes) often reaches its (higher) final error **faster**, whereas the discriminative model (logistic regression) needs more data but ends with lower error (Ng and Jordan, 2002).

(See comparison Table 7.1.)

---

### 2.5 Logistic Regression

**Definition (recap of Unit 3):** *A discriminative linear classifier that models the posterior probability directly with the sigmoid function:*

$$P(y=1\mid\mathbf{x})=\sigma(\mathbf{w}\cdot\mathbf{x}+b)=\frac{1}{1+e^{-(\mathbf{w}\cdot\mathbf{x}+b)}},\qquad\ln\frac{P(y=1\mid\mathbf{x})}{P(y=0\mid\mathbf{x})}=\mathbf{w}\cdot\mathbf{x}+b$$

**Training – conditional maximum likelihood:** maximise $\sum_i\ln P(y_i\mid\mathbf{x}_i)$, which is the same as minimising the log loss; by gradient descent with $\partial J/\partial w_j=\frac1m\sum(p_i-y_i)x_{ij}$ (Unit 3, 3.5). There is no closed-form solution, but the objective is **convex**.

**Regularisation = MAP:** adding an L2 penalty $\frac{\lambda}{2}\lVert\mathbf{w}\rVert^2$ corresponds to a **Gaussian prior on the weights**; the regularised solution is the **MAP estimate** (Bayesian view of weight decay).

**Multi-class:** softmax (multinomial logistic regression): $P(c\mid\mathbf{x})=\dfrac{e^{\mathbf{w}_c\cdot\mathbf{x}}}{\sum_ke^{\mathbf{w}_k\cdot\mathbf{x}}}$.

**Relation to Naive Bayes (generative–discriminative pair):** for Boolean features, the Naive Bayes posterior has **exactly the logistic form** — the log-odds is a linear function of the features, with weights computed from the NB parameters (derivation 3.5; Example 6). So both are *linear classifiers*; they differ in **how the weights are learned**: Naive Bayes estimates each parameter separately by counting (assuming independence), logistic regression chooses all weights jointly to maximise conditional likelihood (no independence assumption, better when features are correlated).

**Advantages:** no independence assumption, well-calibrated probabilities, convex training, regularisation easy. **Disadvantages:** linear boundary, needs more data than NB, iterative training.

---

### 2.6 Bayesian Networks

**Definition:** *A Bayesian (belief) network is a **directed acyclic graph (DAG)** in which each node is a random variable and each directed edge represents a direct (often causal) influence; every node stores a **conditional probability table (CPT)** $P(X_i\mid\text{Parents}(X_i))$.*

**Joint distribution:** the network factorises the full joint probability into small local pieces:

$$P(x_1,\dots,x_n)=\prod_{i=1}^{n}P\big(x_i\mid\text{Parents}(x_i)\big)$$

(derivation: Section 3.6). Nodes with no parents store a prior probability.

**Independence assumption (local Markov property):** each variable is conditionally independent of its **non-descendants given its parents**.

**Compactness:** for n binary variables the full joint table needs $2^n-1$ numbers, whereas a network in which each node has at most k parents needs at most $n\cdot2^k$. Example: the 5-variable *Burglary–Earthquake–Alarm–John–Mary* network needs only **10** parameters instead of **31**.

**Conditional independence and d-separation (three basic structures):**

| Structure | Name | Independence |
|---|---|---|
| $A\to B\to C$ | Chain (serial) | A and C dependent, but **independent given B** (B blocks the path) |
| $A\leftarrow B\to C$ | Common cause (fork) | A and C dependent, **independent given B** |
| $A\to B\leftarrow C$ | **Common effect (collider)** | A and C **independent**, but become **dependent when B (or a descendant) is observed** — "explaining away" |

**Inference:** compute probabilities of query variables given evidence, e.g., $P(R\mid W)$. *Exact methods:* enumeration (sum out hidden variables from the joint), variable elimination, junction-tree; exact inference is NP-hard in general, so *approximate methods* (sampling, e.g., Gibbs sampling / likelihood weighting) are used for large networks. (Example 7.)

**Learning a Bayesian network**
- **Parameter learning (structure known, data complete):** estimate each CPT entry by counting, $P(x\mid u)=\dfrac{N(x,u)}{N(u)}$, with smoothing to avoid zeros. If some variables are hidden/missing, use **EM** (Unit 9).
- **Structure learning:** search over DAGs maximising a score (e.g., BIC/likelihood with penalty) or use conditional-independence tests.

**Naive Bayes as a Bayesian network:** a network with one parent (the class) and all features as children, with no edges between features (diagram 4.2).

**Applications:** medical diagnosis, fault diagnosis, spam filtering, risk assessment, bioinformatics, decision support systems.

---

### 2.7 Markov Networks

**Definition:** *A Markov network (Markov random field, MRF) is an **undirected graph** in which nodes are random variables and edges represent direct (symmetric) dependencies; the joint distribution is a normalised **product of potential functions defined on the cliques** of the graph.*

**Factorisation:**
$$P(\mathbf{x})=\frac{1}{Z}\prod_{C\in\text{cliques}}\psi_C(\mathbf{x}_C),\qquad Z=\sum_{\mathbf{x}}\prod_C\psi_C(\mathbf{x}_C)$$

- **Clique:** a set of nodes that are all connected to each other (usually maximal cliques are used).
- **Potential function** $\psi_C\ge0$: a non-negative "compatibility" score for each configuration of the clique; it is **not** a probability.
- **Z (partition function):** normalising constant making the probabilities sum to 1; computing it is expensive (sum over all configurations).
- **Log-linear form:** $P(\mathbf{x})=\frac1Z\exp\big(\sum_kw_kf_k(\mathbf{x})\big)$ with features $f_k$ and weights $w_k$ (Markov logic networks, CRFs).

**Markov (independence) properties:** a node is conditionally independent of all other nodes **given its neighbours** (its *Markov blanket*); two sets of nodes are independent given a set S that **separates** them in the graph. The **Hammersley–Clifford theorem** states that a strictly positive distribution satisfies these properties **iff** it factorises over the cliques.

**Why use undirected models?** Some relationships are **symmetric** (neighbouring pixels, friends in a social network, neighbouring sites in a lattice) and have no natural direction or cause; cycles are allowed.

**Inference and learning:** the partition function makes exact inference and learning hard in general; use approximate methods — **Gibbs sampling, belief propagation, variational methods**; parameters are learned by maximising likelihood (gradient involves expectations under the model).

**Applications:** image denoising, segmentation and stereo vision (grid MRF: Ising/Potts models), spatial statistics, natural-language tagging (CRFs), social-network analysis.

**Converting a Bayesian network to a Markov network (moralisation):** "marry" the parents of every node (connect them with an edge) and drop edge directions (diagram 4.8).

(See comparison Table 7.5.)

---

## 3. Mathematical Formulas and Derivations

### 3.1 Key formulas

| Formula | Purpose |
|---|---|
| $P(h\mid D)=P(D\mid h)P(h)/P(D)$ | Bayes rule |
| $h_{MAP}=\arg\max_hP(D\mid h)P(h)$; $h_{ML}=\arg\max_hP(D\mid h)$ | MAP and ML hypotheses |
| $\hat{c}=\arg\max_cP(c)\prod_iP(x_i\mid c)$ | Naive Bayes classifier |
| $P(x_i=v\mid c)=\dfrac{n_{ic}+1}{n_c+k}$ | Laplace smoothing |
| $P(x_i=v\mid c)=\dfrac{n_{ic}+mp}{n_c+m}$ | m-estimate |
| $\mathcal{N}(x;\mu,\sigma^2)=\dfrac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/2\sigma^2}$ | Gaussian NB density |
| $P(y=1\mid\mathbf{x})=\sigma(\mathbf{w}\cdot\mathbf{x}+b)$ | Logistic regression |
| $P(x_1..x_n)=\prod_iP(x_i\mid\text{Pa}(x_i))$ | Bayesian network joint |
| $P(\mathbf{x})=\frac1Z\prod_C\psi_C(\mathbf{x}_C)$ | Markov network joint |

### 3.2 Derivation of the Naive Bayes classifier

By Bayes rule $P(c\mid\mathbf{x})=\dfrac{P(c)P(x_1,\dots,x_n\mid c)}{P(\mathbf{x})}$. The denominator is the same for all classes, so $\hat{c}=\arg\max_cP(c)P(x_1,\dots,x_n\mid c)$. Using the chain rule, $P(x_1,\dots,x_n\mid c)=\prod_iP(x_i\mid c,x_1,\dots,x_{i-1})$; the **naive assumption** $x_i\perp x_j\mid c$ removes the conditioning on the other features:

$$\boxed{\hat{c}=\arg\max_cP(c)\prod_{i=1}^{n}P(x_i\mid c)}\ \ ∎$$

### 3.3 Maximum-likelihood estimate of a probability (why "counting" works)

For a Boolean event with k successes in n trials, the likelihood is $L(\theta)=\theta^k(1-\theta)^{n-k}$. Log-likelihood: $\ell=k\ln\theta+(n-k)\ln(1-\theta)$. Setting the derivative to zero:

$$\frac{k}{\theta}-\frac{n-k}{1-\theta}=0\ \Rightarrow\ \boxed{\hat\theta_{ML}=\frac{k}{n}}$$

This is the **relative frequency**, used for every NB parameter. It equals 0 when k = 0 — the source of the zero-frequency problem. ∎

### 3.4 Smoothing as Bayesian estimation

Put a **Beta(a, b)** prior on θ: $P(\theta)\propto\theta^{a-1}(1-\theta)^{b-1}$. After observing k successes in n trials the posterior is **Beta(a + k, b + n − k)**.
- **Posterior mean:** $\hat\theta=\dfrac{k+a}{n+a+b}$.
- With the uniform prior a = b = 1 this gives $\dfrac{k+1}{n+2}$ — **Laplace's rule** (add one to each outcome count; for k outcomes the denominator adds k).
- **MAP estimate:** $\hat\theta_{MAP}=\dfrac{k+a-1}{n+a+b-2}$.
- With $a=mp$ and $a+b=m$ the posterior mean is $\dfrac{k+mp}{n+m}$ — the **m-estimate**. ∎

### 3.5 Naive Bayes has a logistic-regression form (Boolean features)

Let $\theta_{i1}=P(x_i=1\mid c=1)$, $\theta_{i0}=P(x_i=1\mid c=0)$. The posterior log-odds of a Naive Bayes classifier is

$$\ln\frac{P(c=1\mid\mathbf{x})}{P(c=0\mid\mathbf{x})}=\ln\frac{P(c=1)}{P(c=0)}+\sum_i\ln\frac{P(x_i\mid c=1)}{P(x_i\mid c=0)}$$

For a Boolean $x_i$: $\ln\dfrac{P(x_i\mid1)}{P(x_i\mid0)}=x_i\ln\dfrac{\theta_{i1}}{\theta_{i0}}+(1-x_i)\ln\dfrac{1-\theta_{i1}}{1-\theta_{i0}}$. Collecting terms gives $w_0+\sum_iw_ix_i$ with

$$w_i=\ln\frac{\theta_{i1}(1-\theta_{i0})}{\theta_{i0}(1-\theta_{i1})},\qquad w_0=\ln\frac{P(c=1)}{P(c=0)}+\sum_i\ln\frac{1-\theta_{i1}}{1-\theta_{i0}}$$

Hence $P(c=1\mid\mathbf{x})=\sigma(w_0+\sum_iw_ix_i)$ — the logistic form. ∎ (Numerical check: Example 6.)

### 3.6 Factorisation of a Bayesian network

By the **chain rule** (any ordering of the variables, taken so that parents come before children): $P(x_1,\dots,x_n)=\prod_iP(x_i\mid x_1,\dots,x_{i-1})$. The network's independence assumption says that, given its parents, $x_i$ is independent of the other earlier variables, so $P(x_i\mid x_1,\dots,x_{i-1})=P(x_i\mid\text{Parents}(x_i))$. Therefore

$$P(x_1,\dots,x_n)=\prod_{i=1}^nP(x_i\mid\text{Parents}(x_i))\ \ ∎$$

### 3.7 Gaussian Naive Bayes estimates

For class c and continuous feature i: $\hat\mu_{ic}=\frac{1}{N_c}\sum x_i$ and $\hat\sigma_{ic}^2=\frac{1}{N_c}\sum(x_i-\hat\mu_{ic})^2$ (maximum likelihood); then $P(x_i\mid c)=\mathcal{N}(x_i;\hat\mu_{ic},\hat\sigma_{ic}^2)$.

---

## 4. Diagrams and Visual Representations

### 4.1 Bayesian learning – updating beliefs

```mermaid
flowchart LR
    P[Prior P of h] --> B((Bayes rule))
    L[Likelihood P of D given h] --> B
    B --> Q[Posterior P of h given D]
    Q -->|becomes the new prior when more data arrives| P
```

### 4.2 Naive Bayes as a Bayesian network

```mermaid
flowchart TD
    C((Class C)) --> X1((x1))
    C --> X2((x2))
    C --> X3((x3))
    C --> Xn((xn))
```

*(features are independent of each other given the class: $P(\mathbf{x},c)=P(c)\prod P(x_i\mid c)$)*

### 4.3 Naive Bayes – training and prediction

```mermaid
flowchart TD
    A[Training data] --> B[Count class frequencies: P of c]
    A --> C[Count feature values per class: P of x_i given c]
    C --> D[Apply smoothing so no probability is zero]
    B --> E[Model: priors and conditional probabilities]
    D --> E
    N[New instance x] --> F[Compute P c times product of P x_i given c for each class]
    E --> F
    F --> G[Choose class with maximum score]
```

### 4.4 Generative vs discriminative

```
 GENERATIVE: learns P(x | y) P(y)                 DISCRIMINATIVE: learns P(y | x)
 (models each class's distribution)               (models only the boundary)

  p(x|y)                                            x2 |  o  o     /
    ^   o-class   +-class                             |    o   /   + +
    |   /\        /\                                  |  o   /  +   +
    |  /  \      /  \          Bayes rule             |    /  +
    | /    \    /    \         ---------->            +------------- x1
    +------------------> x     decision boundary      learns the line directly
```

### 4.5 Bayesian network – Rain, Sprinkler, Wet grass

```mermaid
flowchart TD
    R["Rain (R)<br/>P(R)=0.2"] --> S["Sprinkler (S)<br/>P(S|R)=0.01<br/>P(S|not R)=0.4"]
    R --> W["Wet grass (W)"]
    S --> W
```

```
 CPT of W:   S     R    | P(W = true | S, R)
             T     T    |  0.99
             T     F    |  0.90
             F     T    |  0.80
             F     F    |  0.00
 Joint:  P(R, S, W) = P(R) * P(S | R) * P(W | S, R)
```

### 4.6 The three basic structures (independence)

```
 Chain          Common cause (fork)        Common effect (collider)
 A -> B -> C      A <- B -> C                A -> B <- C
 A ⊥ C | B        A ⊥ C | B                  A ⊥ C (unobserved B)
 (observe B       (observe B                 A and C become DEPENDENT
  blocks)          blocks)                    once B is observed ("explaining away")
```

### 4.7 Markov networks

```
 Chain: A --- B --- C         Grid (image pixels):     Cliques of the chain:
                                 o --- o --- o           {A, B}  and  {B, C}
 P(a,b,c) = psi(a,b) psi(b,c)    |     |     |           (each has a potential psi)
            / Z                  o --- o --- o
                                 |     |     |
                                 o --- o --- o
```

### 4.8 Moralisation (Bayesian network → Markov network)

```
 Bayesian network:        Step 1: "marry" the parents     Step 2: drop directions
   A     B                    A ===== B                       A ----- B
    \   /                      \     /                         \     /
     v v                        v   v                           \   /
      C                          C                                C
 (A and B are parents of C)  (add edge A-B)                  (clique {A, B, C})
```

---

## 5. Solved Examples

### Example 1 – Bayes rule and the MAP hypothesis

**Problem:** A cancer test: the disease affects 0.8% of people; P(+ | cancer) = 0.98; P(+ | no cancer) = 0.03. A patient tests positive. Find the MAP hypothesis.

**Solution:**
- $P(+)=0.98(0.008)+0.03(0.992)=0.00784+0.02976=0.0376$
- $P(\text{cancer}\mid+)=0.00784/0.0376=\mathbf{0.2085}$
- $P(\neg\text{cancer}\mid+)=0.02976/0.0376=\mathbf{0.7915}$
- **$h_{MAP}$ = no cancer**, even though the test is positive, because the prior of the disease is very low. (Compare the ML hypothesis: $P(+\mid\text{cancer})=0.98>0.03$ → cancer. ML ignores the prior.)

### Example 2 – Naive Bayes on the PlayTennis data

**Problem:** Using the 14-example PlayTennis data (Unit 4), classify $\mathbf{x}$ = (Outlook = Sunny, Temperature = Cool, Humidity = High, Wind = Strong).

**Counts:** 9 Yes, 5 No.

| Feature value | Count in Yes (of 9) | $P(\cdot\mid Yes)$ | Count in No (of 5) | $P(\cdot\mid No)$ |
|---|---|---|---|---|
| Sunny | 2 | 2/9 | 3 | 3/5 |
| Cool | 3 | 3/9 | 1 | 1/5 |
| High humidity | 3 | 3/9 | 4 | 4/5 |
| Strong wind | 3 | 3/9 | 3 | 3/5 |

**Solution:**
- Score(Yes) $=\frac{9}{14}\cdot\frac29\cdot\frac39\cdot\frac39\cdot\frac39=0.6429\times0.00823=\mathbf{0.0053}$
- Score(No) $=\frac{5}{14}\cdot\frac35\cdot\frac15\cdot\frac45\cdot\frac35=0.3571\times0.0576=\mathbf{0.0206}$
- Normalised: $P(Yes\mid\mathbf{x})=0.0053/(0.0053+0.0206)=0.205$; $P(No\mid\mathbf{x})=\mathbf{0.795}$.

**Prediction: PlayTennis = No.**

### Example 3 – Zero-frequency problem and Laplace smoothing

**Problem:** Classify (Overcast, Cool, High, Strong) with the same data (Outlook has 3 values, Temperature 3, Humidity 2, Wind 2).

**Without smoothing:** Overcast never occurs with No (0 of 5) → $P(Overcast\mid No)=0$ → Score(No) = 0 whatever the other features say. Score(Yes) $=\frac{9}{14}\cdot\frac49\cdot\frac39\cdot\frac39\cdot\frac39=0.0106$ → the classifier is forced to predict Yes with certainty (probability 1).

**With Laplace smoothing** ($\frac{n+1}{n_c+k}$):

| Class | Overcast | Cool | High | Strong | Score (prior × product) |
|---|---|---|---|---|---|
| Yes | $\frac{4+1}{9+3}=\frac{5}{12}$ | $\frac{3+1}{12}=\frac13$ | $\frac{3+1}{9+2}=\frac{4}{11}$ | $\frac{4}{11}$ | $0.6429\times0.01837=\mathbf{0.0118}$ |
| No | $\frac{0+1}{5+3}=\frac18$ | $\frac{1+1}{8}=\frac14$ | $\frac{4+1}{5+2}=\frac57$ | $\frac{3+1}{7}=\frac47$ | $0.3571\times0.01276=\mathbf{0.00456}$ |

Normalised: $P(Yes)=0.0118/(0.0118+0.00456)=\mathbf{0.722}$, $P(No)=0.278$. The prediction is still **Yes**, but now with realistic (non-extreme) confidence, and the "No" evidence is not wiped out.

### Example 4 – Multinomial Naive Bayes for text with smoothing

**Training documents:** Spam: "buy cheap now", "cheap offer now"; Ham: "meeting now", "project meeting today". Vocabulary (7 words): buy, cheap, meeting, now, offer, project, today.

- Spam tokens: 6 (buy 1, cheap 2, now 2, offer 1); Ham tokens: 5 (meeting 2, now 1, project 1, today 1). Priors: 0.5 and 0.5.

**Classify "cheap now"** with add-one smoothing, $P(w\mid c)=\dfrac{\text{count}+1}{\text{tokens}_c+|V|}$:
- Spam: $P(cheap)=\frac{3}{13}$, $P(now)=\frac{3}{13}$ → score $=0.5\times\frac{9}{169}=\mathbf{0.02663}$
- Ham: $P(cheap)=\frac{1}{12}$, $P(now)=\frac{2}{12}$ → score $=0.5\times\frac{2}{144}=\mathbf{0.00694}$
- $P(Spam\mid\text{"cheap now"})=0.02663/(0.02663+0.00694)=\mathbf{0.793}$ → **spam**. (Note "cheap" never occurs in Ham; smoothing gives it a small non-zero probability.)

### Example 5 – Gaussian Naive Bayes

**Problem:** Height (cm) data: Male = 170, 175, 180; Female = 155, 160, 165. Equal priors. Classify height 168.

**Solution:** Male: $\mu=175$, $\sigma^2=\frac{25+0+25}{3}=16.67$ ($\sigma=4.08$). Female: $\mu=160$, $\sigma^2=16.67$.
- $P(168\mid M)=\dfrac{1}{\sqrt{2\pi(16.67)}}e^{-49/33.33}=\dfrac{1}{10.23}(0.2299)=\mathbf{0.02247}$
- $P(168\mid F)=\dfrac{1}{10.23}e^{-64/33.33}=\dfrac{1}{10.23}(0.1466)=\mathbf{0.01433}$
- $P(M\mid168)=\dfrac{0.02247}{0.02247+0.01433}=\mathbf{0.611}$ → **Male**.

### Example 6 – Naive Bayes gives a logistic-regression form

**Problem:** One Boolean feature; $P(c=1)=P(c=0)=0.5$; $\theta_{11}=P(x=1\mid c=1)=0.8$, $\theta_{10}=P(x=1\mid c=0)=0.4$. Find the equivalent logistic weights and $P(c=1\mid x)$.

**Solution:** (natural logs)
- $w_1=\ln\dfrac{0.8(1-0.4)}{0.4(1-0.8)}=\ln\dfrac{0.48}{0.08}=\ln6=\mathbf{1.792}$
- $w_0=\ln\dfrac{0.5}{0.5}+\ln\dfrac{1-0.8}{1-0.4}=0+\ln\tfrac13=\mathbf{-1.099}$
- $x=1$: log-odds $=-1.099+1.792=0.693$ → $P(c=1\mid x=1)=\sigma(0.693)=\mathbf{0.667}$
- $x=0$: $\sigma(-1.099)=\mathbf{0.25}$

*Direct Bayes check:* $P(c=1\mid x=1)=\frac{0.8(0.5)}{0.8(0.5)+0.4(0.5)}=\frac{0.4}{0.6}=0.667$ ✔; $P(c=1\mid x=0)=\frac{0.2(0.5)}{0.2(0.5)+0.6(0.5)}=0.25$ ✔.

### Example 7 – Inference in a Bayesian network (Rain–Sprinkler–Wet grass)

Use the network and CPTs of diagram 4.5.

**(a) A joint probability:** $P(R,\neg S,W)=P(R)P(\neg S\mid R)P(W\mid\neg S,R)=0.2\times0.99\times0.8=\mathbf{0.1584}$.

**(b) $P(R\mid W)$ by enumeration:** list $P(R,S,W)$:

| R | S | $P(R)P(S\mid R)P(W\mid S,R)$ | Value |
|---|---|---|---|
| T | T | $0.2\times0.01\times0.99$ | 0.00198 |
| T | F | $0.2\times0.99\times0.80$ | 0.15840 |
| F | T | $0.8\times0.40\times0.90$ | 0.28800 |
| F | F | $0.8\times0.60\times0.00$ | 0.00000 |

- $P(W)=0.00198+0.1584+0.288+0=\mathbf{0.4484}$
- $P(R\mid W)=\dfrac{0.00198+0.1584}{0.4484}=\dfrac{0.16038}{0.4484}=\mathbf{0.358}$
- $P(S\mid W)=\dfrac{0.00198+0.288}{0.4484}=\mathbf{0.647}$

**(c) Explaining away:** also observe that the sprinkler was on: $P(R\mid W,S)=\dfrac{0.00198}{0.00198+0.288}=\mathbf{0.0068}$. Knowing the sprinkler was on explains the wet grass, so the probability of rain drops from 0.358 to 0.007 (the collider effect, diagram 4.6).

### Example 8 – Markov network on a chain A – B – C

Potentials: $\psi(x,y)=2$ if $x=y$, $1$ otherwise, for both cliques {A,B} and {B,C}; all variables binary.

**Unnormalised scores** $\psi(a,b)\psi(b,c)$:

| (a,b,c) | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
|---|---|---|---|---|---|---|---|---|
| Score | 4 | 2 | 1 | 2 | 2 | 1 | 2 | 4 |

- **Partition function** $Z=4+2+1+2+2+1+2+4=\mathbf{18}$.
- $P(0,0,0)=4/18=\mathbf{0.222}$; $P(A=C)=(4+1+1+4)/18=\mathbf{0.556}$; $P(B=0)=(4+2+2+1)/18=\mathbf{0.5}$.
- **Conditional independence check** $A\perp C\mid B$: $P(A=0,C=0\mid B=0)=4/9=0.444$ and $P(A=0\mid B=0)\,P(C=0\mid B=0)=\frac69\cdot\frac69=0.444$ ✔.

---

## 6. Algorithms and Python Implementation

### 6.1 Naive Bayes (pseudocode with smoothing)

```
TRAIN(examples with classes):
  for each class c:   P(c) <- N_c / N
  for each class c, feature i, value v:
        P(x_i = v | c) <- ( count(x_i = v, c) + alpha ) / ( N_c + alpha * k_i )      (k_i = #values of feature i)
PREDICT(x):
  for each class c:   score(c) <- log P(c) + sum_i log P(x_i | c)
  return argmax_c score(c)
```

**Dry run:** Examples 2–4. **Complexity:** training O(N·n); prediction O(n·k).

### 6.2 Python – Naive Bayes from scratch (PlayTennis)

```python
data = [("Sunny","Hot","High","Weak","No"), ("Sunny","Hot","High","Strong","No"),
        ("Overcast","Hot","High","Weak","Yes"), ("Rain","Mild","High","Weak","Yes"),
        ("Rain","Cool","Normal","Weak","Yes"), ("Rain","Cool","Normal","Strong","No"),
        ("Overcast","Cool","Normal","Strong","Yes"), ("Sunny","Mild","High","Weak","No"),
        ("Sunny","Cool","Normal","Weak","Yes"), ("Rain","Mild","Normal","Weak","Yes"),
        ("Sunny","Mild","Normal","Strong","Yes"), ("Overcast","Mild","High","Strong","Yes"),
        ("Overcast","Hot","Normal","Weak","Yes"), ("Rain","Mild","High","Strong","No")]
values = [sorted({r[i] for r in data}) for i in range(4)]

def naive_bayes(x, alpha=0):
    scores = {}
    for c in ("Yes", "No"):
        rows = [r for r in data if r[4] == c]
        s = len(rows) / len(data)                         # prior
        for i, v in enumerate(x):
            cnt = sum(1 for r in rows if r[i] == v)
            s *= (cnt + alpha) / (len(rows) + alpha * len(values[i]))
        scores[c] = s
    total = sum(scores.values())
    return scores, {c: s / total for c, s in scores.items()}

print(naive_bayes(("Sunny", "Cool", "High", "Strong")))
# Yes 0.0053, No 0.0206 -> P(No) = 0.795
print(naive_bayes(("Overcast", "Cool", "High", "Strong"), alpha=0))   # No = 0 (zero frequency)
print(naive_bayes(("Overcast", "Cool", "High", "Strong"), alpha=1))   # Yes 0.0118, No 0.00456 -> P(Yes) = 0.722
```

### 6.3 Python – text classification and Gaussian NB (scikit-learn)

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB, GaussianNB

docs = ["buy cheap now", "cheap offer now", "meeting now", "project meeting today"]
y = [1, 1, 0, 0]                                   # 1 = spam, 0 = ham
cv = CountVectorizer();  X = cv.fit_transform(docs)
model = MultinomialNB(alpha=1).fit(X, y)           # alpha = Laplace smoothing
print(model.predict_proba(cv.transform(["cheap now"])))   # [[0.207 0.793]]

heights = [[170], [175], [180], [155], [160], [165]];  sex = [1, 1, 1, 0, 0, 0]
print(GaussianNB().fit(heights, sex).predict_proba([[168]]))   # about [[0.389 0.611]]
```

### 6.4 Python – Bayesian network inference by enumeration

```python
P_R = 0.2
P_S = {True: 0.01, False: 0.4}                                  # P(S=T | R)
P_W = {(True, True): 0.99, (True, False): 0.9,                  # P(W=T | S, R)
       (False, True): 0.8, (False, False): 0.0}

def joint(r, s, w):
    p = P_R if r else 1 - P_R
    p *= P_S[r] if s else 1 - P_S[r]
    pw = P_W[(s, r)]
    return p * (pw if w else 1 - pw)

TF = (True, False)
p_w   = sum(joint(r, s, True) for r in TF for s in TF)          # 0.4484
p_r_w = sum(joint(True, s, True) for s in TF) / p_w             # 0.358
p_r_ws = joint(True, True, True) / sum(joint(r, True, True) for r in TF)   # 0.0068
print(p_w, p_r_w, p_r_ws)
```

### 6.5 Python – Markov network partition function (brute force)

```python
import itertools
psi = lambda a, b: 2 if a == b else 1
scores = {s: psi(s[0], s[1]) * psi(s[1], s[2]) for s in itertools.product([0, 1], repeat=3)}
Z = sum(scores.values())                 # 18
print(Z, scores[(0, 0, 0)] / Z)          # 18  0.2222
```

*(All numbers shown in the comments were checked by running the code. Brute-force computation of Z needs $2^n$ terms, which is why approximate inference is used for large Markov networks.)*

---

## 7. Comparison Tables

### 7.1 Generative vs Discriminative models

| Basis | Generative | Discriminative |
|---|---|---|
| Models | Joint $P(\mathbf{x},y)=P(\mathbf{x}\mid y)P(y)$ | Conditional $P(y\mid\mathbf{x})$ or the boundary |
| Prediction | Via Bayes rule | Directly |
| Estimation | Maximise joint likelihood (often counting) | Maximise conditional likelihood (iterative) |
| Examples | Naive Bayes, HMM, GMM, Bayesian networks | Logistic regression, SVM, neural networks, CRF |
| Small data | Often better / converges faster | Needs more data |
| Large data | Higher asymptotic error if assumptions wrong | Usually lower error |
| Extra abilities | Generate data, handle missing/unlabelled data | Usually better accuracy on the classification task |

### 7.2 Naive Bayes vs Logistic Regression

| Basis | Naive Bayes | Logistic Regression |
|---|---|---|
| Type | Generative | Discriminative |
| Assumption | Features independent given class | No independence assumption |
| Training | Counting – closed form, one pass | Gradient descent – iterative |
| Decision boundary | Linear (for Boolean/Gaussian equal-variance features) | Linear |
| Correlated features | Double-counted, probabilities over-confident | Handled by joint weight learning |
| Data required | Little | More |

### 7.3 Types of Naive Bayes

| Type | Features | Typical use |
|---|---|---|
| Gaussian NB | Continuous (assumed normal per class) | Measurements, sensor data |
| Multinomial NB | Word counts | Text classification |
| Bernoulli NB | Binary presence/absence | Short documents, binary features |

### 7.4 MLE vs MAP vs Smoothed estimates

| Method | Estimate of a probability | Prior used? |
|---|---|---|
| ML | $k/n$ | No (can give 0 or 1) |
| Laplace smoothing | $(k+1)/(n+2)$ for Boolean | Uniform Beta(1,1), posterior mean |
| m-estimate | $(k+mp)/(n+m)$ | Prior mean p, strength m |
| MAP | $(k+a-1)/(n+a+b-2)$ | Beta(a, b), posterior mode |

### 7.5 Bayesian Networks vs Markov Networks

| Basis | Bayesian network | Markov network |
|---|---|---|
| Graph | Directed acyclic (DAG) | Undirected (cycles allowed) |
| Edge meaning | Direct influence (often causal) | Symmetric association |
| Parameters | Conditional probability tables | Potential functions on cliques |
| Joint distribution | $\prod P(x_i\mid\text{Pa}(x_i))$ | $\frac1Z\prod\psi_C$ |
| Normalisation | Automatic (each CPT sums to 1) | Needs partition function Z (hard) |
| Independence test | d-separation | Graph separation / Markov blanket |
| Typical uses | Diagnosis, causal reasoning | Images, spatial data, CRFs |

### 7.6 Smoothing methods in practice

| Situation | Choice |
|---|---|
| Text, large vocabulary | Add-α with α ≤ 1 (α = 1 is Laplace) |
| Prior knowledge of probability available | m-estimate with p, m |
| Continuous features | Floor on variance in Gaussian NB |
| Plenty of data | Smoothing has little effect (small α) |

---

## 8. Exam Questions and Answers

### 2-Mark Questions

**Q1. State Bayes rule.**
$P(h\mid D)=\dfrac{P(D\mid h)P(h)}{P(D)}$ — posterior = likelihood × prior / evidence.

**Q2. Differentiate between MAP and ML hypotheses.**
$h_{MAP}=\arg\max P(D\mid h)P(h)$ uses the prior; $h_{ML}=\arg\max P(D\mid h)$ ignores the prior (equal to MAP when all priors are equal).

**Q3. What is the Naive Bayes assumption?**
All features are conditionally independent of each other given the class label, so $P(\mathbf{x}\mid c)=\prod_iP(x_i\mid c)$.

**Q4. Why is Naive Bayes called "naive"?**
Because the independence assumption is a strong simplification that is rarely true in real data.

**Q5. What is the zero-frequency problem?**
A feature value never seen with a class gives probability 0 and makes the whole product 0; solved by smoothing.

**Q6. Write the Laplace smoothing formula.**
$P(x_i=v\mid c)=\dfrac{n_{ic}+1}{n_c+k}$, where k = number of possible values of the feature.

**Q7. What is a generative model? Give two examples.**
A model of the joint distribution $P(\mathbf{x},y)$ that can generate data; e.g., Naive Bayes, Hidden Markov Model.

**Q8. What is a discriminative model? Give two examples.**
A model of $P(y\mid\mathbf{x})$ (or of the decision boundary) directly; e.g., logistic regression, SVM.

**Q9. What is a Bayesian network?**
A directed acyclic graph whose nodes are random variables and whose edges show direct dependence; each node has a CPT $P(X\mid\text{Parents}(X))$ and the joint is the product of the CPTs.

**Q10. What is a Markov network?**
An undirected graphical model whose joint distribution is a normalised product of potential functions over the cliques of the graph.

**Q11. What is the partition function?**
The normalising constant $Z=\sum_{\mathbf{x}}\prod_C\psi_C(\mathbf{x}_C)$ that makes the Markov-network probabilities sum to 1.

**Q12. What is "explaining away"?**
In a collider $A\to B\leftarrow C$, observing B makes A and C dependent: evidence for one cause lowers the probability of the other.

---

### 5-Mark Questions

**Q1. Explain Bayes rule and the MAP and ML hypotheses with an example.**
*Answer:* Formula and terms (prior, likelihood, evidence, posterior) → $h_{MAP}$ and $h_{ML}$ definitions → Example 1 (posterior of cancer = 0.2085; MAP = no cancer while ML = cancer) → diagram 4.1.

**Q2. Explain the Naive Bayes classifier with its assumption, formula and algorithm.**
*Answer:* Independence assumption and parameter saving ($2^n$ vs n) → classifier $\arg\max P(c)\prod P(x_i\mid c)$ → training by counting, prediction steps (flowchart 4.3) → advantages/disadvantages → short numerical (Example 2).

**Q3. What is the zero-frequency problem? Explain parameter smoothing methods.**
*Answer:* Problem with example (Example 3) → Laplace, add-α, m-estimate formulas (Table in 2.3) → Bayesian interpretation (Beta prior, derivation 3.4) → effect of large and small α.

**Q4. Differentiate generative and discriminative models.**
*Answer:* Definitions with $P(\mathbf{x},y)$ vs $P(y\mid\mathbf{x})$ → examples → training objectives → small vs large data behaviour → Table 7.1 → diagram 4.4.

**Q5. Explain the relationship between Naive Bayes and logistic regression.**
*Answer:* Both linear classifiers; NB posterior log-odds $=w_0+\sum w_ix_i$ with weights from the NB parameters (derivation 3.5, Example 6); difference in learning (counting vs conditional likelihood) and in the independence assumption → Table 7.2.

**Q6. Explain Bayesian networks and conditional independence using an example.**
*Answer:* DAG + CPTs, joint factorisation → diagram 4.5 → d-separation structures (4.6) → compactness (10 vs 31 parameters) → a joint probability calculation (Example 7a).

**Q7. Explain Markov networks. How do they differ from Bayesian networks?**
*Answer:* Undirected graph, cliques, potentials, $P=\frac1Z\prod\psi$, Markov blanket → example (chain A–B–C, Z = 18) → Table 7.5 → moralisation (diagram 4.8).

---

### 10-Mark Questions

**Q1. Explain the Naive Bayes learning algorithm in detail. Derive the classifier, explain the zero-frequency problem and smoothing, and solve a numerical example.**

*Answer outline:*
1. **Bayes rule and the classification rule;** parameter explosion without independence.
2. **Derivation** of the Naive Bayes classifier (3.2); MLE counting (3.3).
3. **Algorithm** (6.1) with flowchart 4.3; variants (Gaussian, multinomial, Bernoulli).
4. **Zero-frequency problem;** Laplace, add-α, m-estimate; Bayesian justification (3.4).
5. **Numerical:** Example 2 (P(No) = 0.795) and Example 3 (zero frequency, smoothed result P(Yes) = 0.722).
6. **Advantages / disadvantages;** applications to text.

**Q2. Compare generative and discriminative learning. Explain logistic regression and show how Naive Bayes leads to the logistic form.**

*Answer outline:*
1. Definitions, objective functions, examples; diagram 4.4; Table 7.1.
2. **Logistic regression:** model, conditional likelihood training, regularisation as MAP, softmax.
3. **Derivation 3.5** (NB log-odds is linear) and Example 6 (w₁ = ln 6 = 1.792, w₀ = −1.099, P = 0.667 / 0.25).
4. Behaviour with small and large data; Table 7.2.
5. Conclusion: choose NB for little data/fast training, logistic regression for more data and correlated features.

**Q3. What is a Bayesian network? Explain its structure, conditional independence, inference and learning. Solve for P(Rain | Wet grass) in the rain–sprinkler network.**

*Answer outline:*
1. **Definition,** DAG, CPTs, factorisation (derivation 3.6), compactness.
2. **Independence:** chain, fork, collider (diagram 4.6), explaining away.
3. **Inference by enumeration:** Example 7 — P(W) = 0.4484, P(R | W) = 0.358, P(S | W) = 0.647; explaining away P(R | W, S) = 0.0068.
4. **Learning:** parameters by counting (with smoothing), structure by score search; EM for missing data.
5. **Naive Bayes as a special network;** applications.

**Q4. Explain Markov networks (Markov random fields): structure, factorisation, independence properties, inference and applications. Compare with Bayesian networks.**

*Answer outline:*
1. Undirected graph, cliques, potentials, $P=\frac1Z\prod\psi_C$, partition function, log-linear form.
2. Markov properties (Markov blanket), Hammersley–Clifford theorem.
3. **Example 8:** chain A–B–C, Z = 18, P(0,0,0) = 0.222, verification of $A\perp C\mid B$.
4. Inference and learning difficulties (Z); Gibbs sampling, belief propagation.
5. Applications: image denoising, CRFs.
6. **Table 7.5** and moralisation (diagram 4.8).

---

### Numerical Questions

**N1.** 30% of patients have disease D. A test gives P(+ | D) = 0.9 and P(+ | not D) = 0.2. Find P(D | +).

*Solution:* $P(+)=0.9(0.3)+0.2(0.7)=0.27+0.14=0.41$; $P(D\mid+)=0.27/0.41=\mathbf{0.659}$.

**N2.** A Naive Bayes model has P(Y) = 0.6, P(N) = 0.4; $P(x_1=1\mid Y)=0.7$, $P(x_2=1\mid Y)=0.5$; $P(x_1=1\mid N)=0.2$, $P(x_2=1\mid N)=0.9$. Classify $\mathbf{x}=(1,0)$.

*Solution:* Score(Y) $=0.6(0.7)(1-0.5)=0.21$; Score(N) $=0.4(0.2)(1-0.9)=0.008$. $P(Y\mid\mathbf{x})=0.21/0.218=\mathbf{0.963}$ → **class Y**.

**N3.** In a spam classifier the word "prize" occurs 0 times among 20 spam tokens; the vocabulary has 100 words. Find P(prize | spam) with add-one smoothing; and for a word occurring 4 times.

*Solution:* $\frac{0+1}{20+100}=\mathbf{0.00833}$; $\frac{4+1}{120}=\mathbf{0.0417}$.

**N4.** For a class with $n_c=10$ examples and $n_{ic}=0$, find the m-estimate with prior p = 0.25 and m = 4.

*Solution:* $\dfrac{0+4(0.25)}{10+4}=\dfrac{1}{14}=\mathbf{0.0714}$.

**N5.** Using the CPTs of diagram 4.5, find $P(R=T,S=F,W=T)$.

*Solution:* $P(R)P(\neg S\mid R)P(W\mid\neg S,R)=0.2\times0.99\times0.8=\mathbf{0.1584}$.

**N6.** How many parameters does the full joint of 5 binary variables need? How many does the Burglary network (B, E, A | B,E, J | A, M | A) need? And 10 binary variables with at most 3 parents each (upper bound)?

*Solution:* Full joint $2^5-1=\mathbf{31}$. Burglary network: $B:1$, $E:1$, $A:4$, $J:2$, $M:2$ → **10**. For 10 variables: at most $10\times2^3=\mathbf{80}$ versus $2^{10}-1=1023$.

**N7.** A Markov network on A–B has potentials ψ(0,0) = 3, ψ(0,1) = 1, ψ(1,0) = 1, ψ(1,1) = 3. Find Z, P(0,0) and P(A = 0).

*Solution:* $Z=3+1+1+3=\mathbf{8}$; $P(0,0)=3/8=\mathbf{0.375}$; $P(A=0)=(3+1)/8=\mathbf{0.5}$.

**N8.** Gaussian NB: class A has mean 10, variance 4; class B has mean 14, variance 4; equal priors. Which class is more likely for x = 11? (No need to compute the full density.)

*Solution:* Same variance, equal priors → the class whose mean is closer wins: $|11-10|=1<|11-14|=3$ → **class A** (decision boundary at x = 12).

---

## 9. Unit Revision

### Important definitions

- **Bayes rule:** posterior ∝ likelihood × prior. **MAP:** maximise posterior; **ML:** maximise likelihood.
- **Naive Bayes:** features independent given the class.
- **Smoothing:** pseudo-counts that prevent zero probabilities.
- **Generative:** models P(x, y). **Discriminative:** models P(y | x).
- **Bayesian network:** DAG + CPTs. **Markov network:** undirected graph + clique potentials, normalised by Z.

### Important formulas

- $P(h\mid D)=P(D\mid h)P(h)/P(D)$
- $\hat{c}=\arg\max_cP(c)\prod_iP(x_i\mid c)$
- Laplace: $(n_{ic}+1)/(n_c+k)$; m-estimate: $(n_{ic}+mp)/(n_c+m)$
- NB → LR: $w_i=\ln\frac{\theta_{i1}(1-\theta_{i0})}{\theta_{i0}(1-\theta_{i1})}$
- BN: $P(\mathbf{x})=\prod P(x_i\mid\text{Pa}(x_i))$; MN: $P(\mathbf{x})=\frac1Z\prod\psi_C(\mathbf{x}_C)$

### Important diagrams

Bayesian updating; Naive Bayes network and flowchart; generative vs discriminative; rain–sprinkler network; chain/fork/collider; Markov chain and grid; moralisation.

### Important algorithms

Naive Bayes training and prediction; inference by enumeration; parameter learning in Bayesian networks by counting.

### Quick revision points

- Naive Bayes needs **n** parameters per class instead of 2ⁿ−1.
- **Always smooth** (Laplace) and **use logs** for products in practice.
- NB and logistic regression are a **generative–discriminative pair**; both give a linear boundary.
- Discriminative models usually win with large data; generative models win with small data.
- In a collider, **observing the child makes the parents dependent** (explaining away).
- Markov networks: undirected, symmetric, need **partition function Z**.
- Worked examples to remember: NB PlayTennis → No (0.795); Bayesian network P(R | W) = 0.358; Markov chain Z = 18.

### Common mistakes to avoid

- Forgetting the **prior** P(c) in Naive Bayes.
- Forgetting to add **k (number of values)** in the Laplace denominator.
- Saying Naive Bayes needs features to be truly independent (only conditional independence given the class is assumed).
- Mixing up P(A | B) with P(B | A).
- Calling potentials in Markov networks "probabilities" (they are unnormalised).
- Drawing a Bayesian network with a **cycle** (must be a DAG).
- Forgetting to normalise when posterior probabilities (not just the class) are asked.

---

## 10. Final Syllabus Checklist

| # | Syllabus Topic | Covered |
|---|---|---|
| 1 | Probability Theory and Bayes Rule | ✅ (2.1) |
| 2 | Naive Bayes Learning Algorithm | ✅ (2.2) |
| 3 | Parameter Smoothing | ✅ (2.3) |
| 4 | Generative vs Discriminative Training | ✅ (2.4) |
| 5 | Logistic Regression | ✅ (2.5) |
| 6 | Bayesian Networks | ✅ (2.6) |
| 7 | Markov Networks | ✅ (2.7) |

**All topics of Unit 8 are covered.**
