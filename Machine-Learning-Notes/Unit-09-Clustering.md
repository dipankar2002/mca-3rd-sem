# Unit 9 – Clustering and Unsupervised Learning

> **Syllabus:** Learning from Unclassified Data · Clustering · Hierarchical Agglomerative Clustering · K-Means Partitional Clustering · Expectation Maximization (EM) · Semi-supervised Learning with EM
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

In the earlier units (regression, classification, trees, SVM, neural networks) every training example came with a **label**. In practice, labels are expensive, but unlabelled data is abundant. **Unsupervised learning** discovers hidden structure in **unlabelled (unclassified) data**; its most important task is **clustering** — grouping similar examples together.

**Importance:** clustering is used for customer segmentation, document organisation, image segmentation, anomaly detection and data exploration. **EM (Expectation Maximization)** is the general algorithm for learning probabilistic models with hidden variables (it generalises K-Means), and it also lets us use **unlabelled data to improve a classifier** (semi-supervised learning).

**Overview of topics**

| Topic | One-line summary |
|---|---|
| Learning from unclassified data | Find structure without labels; distance/similarity measures |
| Clustering | Group similar objects; types, evaluation, applications |
| Hierarchical agglomerative clustering | Merge closest clusters bottom-up; result = dendrogram |
| K-Means | Partition data into K clusters by iteratively updating centroids |
| EM | Iterative maximum-likelihood with hidden variables (soft clustering, Gaussian mixtures) |
| Semi-supervised learning with EM | Treat missing labels as hidden variables and use EM |

---

## 2. Detailed Theory

### 2.1 Learning from Unclassified Data

**Definition:** *Unsupervised learning is learning from data that has no class labels or target values; the algorithm must find patterns, groups or structure by itself.* Input: $\{\mathbf{x}_1,\dots,\mathbf{x}_n\}$ (no $y_i$).

**Main tasks**

| Task | Goal | Example |
|---|---|---|
| **Clustering** | Group similar examples | Customer segmentation |
| **Density estimation** | Model the probability distribution of data | Gaussian mixture model |
| **Dimensionality reduction** | Reduce features while keeping structure (Unit 10) | PCA |
| **Association rule mining** | Find items that occur together | Market-basket analysis |
| **Anomaly detection** | Find unusual examples | Fraud detection |

**Why learn from unlabelled data?** labelling is costly and slow; unlabelled data is plentiful; it helps to **explore and understand** data, to **pre-process** it, and to generate **features** for supervised learning.

**Similarity and distance measures** — all clustering depends on how "closeness" is defined (norms: Unit 2):

| Measure | Formula | Use |
|---|---|---|
| Euclidean (L2) | $d(\mathbf{x},\mathbf{y})=\sqrt{\sum(x_i-y_i)^2}$ | Default for numeric data |
| Manhattan (L1) | $\sum\lvert x_i-y_i\rvert$ | Robust to outliers, grid-like data |
| Minkowski | $(\sum\lvert x_i-y_i\rvert^p)^{1/p}$ | General form |
| Cosine similarity | $\dfrac{\mathbf{x}\cdot\mathbf{y}}{\lVert\mathbf{x}\rVert\lVert\mathbf{y}\rVert}$ (distance = 1 − similarity) | Text documents |
| Hamming | Number of positions that differ | Categorical / binary data |
| Jaccard | $1-\dfrac{\lvert A\cap B\rvert}{\lvert A\cup B\rvert}$ | Sets |

**Practical points:** standardise features first (otherwise large-scale features dominate the distance); remove or handle outliers; the **curse of dimensionality** makes distances less meaningful in very high dimensions. Evaluating unsupervised learning is harder because there is no ground truth (see 2.2).

---

### 2.2 Clustering

**Definition:** *Clustering is the task of partitioning a set of objects into groups (clusters) so that objects in the same cluster are **similar** to each other (high intra-cluster similarity) and **dissimilar** to objects in other clusters (low inter-cluster similarity).*

**Types of clustering**

| Basis | Types |
|---|---|
| Structure | **Partitional** (flat; K-Means, K-Medoids) vs **Hierarchical** (tree; agglomerative, divisive) |
| Membership | **Hard** (each point in exactly one cluster) vs **Soft / fuzzy** (a point belongs to clusters with probabilities; EM/GMM, fuzzy C-means) |
| Principle | Centroid-based (K-Means), connectivity-based (hierarchical), **density-based** (DBSCAN – clusters are dense regions), **model-based** (mixture models with EM) |

**Cluster validity (evaluation)**

- **Internal measures** (no labels): **SSE / WCSS** (within-cluster sum of squares, lower is better); **Silhouette coefficient** for a point: $s=\dfrac{b-a}{\max(a,b)}\in[-1,1]$, where a = average distance to points in its own cluster and b = average distance to the nearest other cluster; close to 1 = well clustered, ≈ 0 = on a boundary, negative = probably in the wrong cluster; Davies–Bouldin index.
- **External measures** (when true labels exist): purity, Rand index, normalised mutual information.
- **Choosing the number of clusters:** the **elbow method** (plot SSE vs K and pick the "bend") and the silhouette score.

**Requirements / challenges:** choosing K, scalability, handling clusters of different shapes, sizes and densities, noise and outliers, high dimensions, interpretability.

**Applications:** market/customer segmentation, grouping news/documents, image segmentation and compression, gene-expression analysis, anomaly detection, recommendation systems, social-network community detection.

---

### 2.3 Hierarchical Agglomerative Clustering (HAC)

**Definition:** *HAC is a **bottom-up** clustering method that starts with every data point as its own cluster and repeatedly **merges the two closest clusters** until only one cluster remains, producing a tree of merges called a **dendrogram**.* (The opposite, top-down method is *divisive* clustering.)

**Algorithm**
1. Start with n clusters, each containing one point; compute the n × n **distance matrix**.
2. Find the **two closest clusters** $C_i,C_j$ and merge them into one cluster.
3. **Update** the distances between the new cluster and all remaining clusters (according to the linkage criterion).
4. Repeat steps 2–3 until a single cluster remains (n − 1 merges).
5. **Cut the dendrogram** at a chosen height to obtain the desired number of clusters.

**Linkage criteria** (distance between two clusters A and B)

| Linkage | $d(A,B)$ | Behaviour |
|---|---|---|
| **Single** (nearest neighbour) | $\min_{a\in A,b\in B}d(a,b)$ | Can find elongated clusters but suffers from the **chaining effect**; sensitive to noise |
| **Complete** (farthest neighbour) | $\max_{a\in A,b\in B}d(a,b)$ | Compact, similar-sized clusters; sensitive to outliers |
| **Average** (UPGMA) | $\dfrac{1}{\lvert A\rvert\lvert B\rvert}\sum_{a,b}d(a,b)$ | Compromise between single and complete |
| **Centroid** | distance between cluster means | Can give inversions in the dendrogram |
| **Ward** | merge that gives the smallest increase in total SSE | Compact clusters, similar to K-Means |

**Dendrogram:** a tree whose leaves are the data points; the **height** of a merge equals the distance at which the clusters were joined. Cutting horizontally at a height yields clusters; a large vertical gap suggests a natural number of clusters.

**Properties:** no need to specify K in advance; deterministic (no random start); gives a hierarchy (multi-level view); but **greedy** — a merge can never be undone; sensitive to noise and linkage choice.

**Complexity:** the naive algorithm takes **O(n³)** time and **O(n²)** memory (distance matrix); with a priority queue O(n² log n); single linkage can be done in O(n²). Hence HAC is unsuitable for very large datasets.

(Worked example: Section 5, Example 2.)

---

### 2.4 K-Means Partitional Clustering

**Definition:** *K-Means partitions n data points into K non-overlapping clusters, each represented by its **centroid** (mean), by minimising the total within-cluster sum of squared distances.*

**Objective (SSE / distortion):**
$$J=\sum_{k=1}^{K}\sum_{\mathbf{x}\in C_k}\lVert\mathbf{x}-\boldsymbol\mu_k\rVert^2$$

**Algorithm (Lloyd's algorithm)**
1. Choose K and **initialise K centroids** (random points from the data, or K-Means++).
2. **Assignment step:** assign each point to the cluster with the **nearest centroid**.
3. **Update step:** recompute each centroid as the **mean** of the points assigned to it.
4. Repeat steps 2–3 until the assignments no longer change (or J changes very little, or a maximum number of iterations is reached).

**Properties**
- J **decreases (never increases)** at every step, and there are finitely many partitions, so the algorithm **always converges** — but only to a **local minimum**, which depends on the initial centroids (Section 3.2).
- Run it several times with different initialisations and keep the lowest J; **K-Means++** picks initial centroids that are far apart and gives better results.
- **Complexity:** O(n·K·d·t) time for n points, d dimensions, t iterations — **linear in n**, so it scales to large data. Space O(n·d + K·d).

**Choosing K:** elbow method (plot J against K), silhouette score, domain knowledge.

**Advantages:** simple, fast, scalable, easy to interpret. **Disadvantages:** K must be specified; sensitive to initialisation and **outliers** (the mean is not robust); assumes **spherical clusters of similar size**; works only with numeric data; cannot find non-convex shapes; hard assignments only.

**Variants:** **K-Medoids (PAM)** — uses actual data points as centres (robust to outliers, any distance); **K-Means++**; **Mini-batch K-Means**; **Fuzzy C-Means** (soft membership); **Bisecting K-Means**.

(Worked example: Section 5, Example 3.)

---

### 2.5 Expectation Maximization (EM)

**Problem:** many models contain **hidden (latent) variables** or the data has **missing values**. Examples: in a mixture of Gaussians we observe the points x but not *which component z generated each point*. Direct maximum-likelihood estimation is then hard, because the likelihood contains a sum inside a logarithm: $\log\sum_zp(x,z\mid\theta)$.

**Definition:** *EM is an iterative algorithm for finding maximum-likelihood (or MAP) estimates of the parameters of a model with hidden variables. Each iteration has two steps: an **E-step** that estimates the hidden variables using the current parameters, and an **M-step** that re-estimates the parameters assuming those estimates.* (Dempster, Laird and Rubin, 1977)

**General EM**
1. **Initialise** parameters $\theta^{(0)}$.
2. **E-step:** compute the posterior distribution of the hidden variables given the data and the current parameters, $P(z\mid x,\theta^{(t)})$, i.e. the **expected** complete-data log-likelihood
   $Q(\theta\mid\theta^{(t)})=E_{z\mid x,\theta^{(t)}}\big[\log p(x,z\mid\theta)\big]$.
3. **M-step:** $\theta^{(t+1)}=\arg\max_\theta Q(\theta\mid\theta^{(t)})$.
4. Repeat until the log-likelihood (or the parameters) stops changing.

**EM for a Gaussian Mixture Model (GMM) — soft clustering**

*Model:* $p(\mathbf{x})=\sum_{k=1}^{K}\pi_k\,\mathcal{N}(\mathbf{x}\mid\mu_k,\sigma_k^2)$, with mixing weights $\pi_k\ge0$, $\sum\pi_k=1$. The hidden variable $z_i$ says which component generated $\mathbf{x}_i$.

- **E-step** — compute the **responsibility** (posterior probability) that component k generated point i:
  $$\gamma_{ik}=\frac{\pi_k\,\mathcal{N}(x_i\mid\mu_k,\sigma_k^2)}{\sum_{j}\pi_j\,\mathcal{N}(x_i\mid\mu_j,\sigma_j^2)}$$
- **M-step** — re-estimate the parameters using the responsibilities as soft counts. With $N_k=\sum_i\gamma_{ik}$:
  $$\mu_k=\frac{\sum_i\gamma_{ik}x_i}{N_k},\qquad\sigma_k^2=\frac{\sum_i\gamma_{ik}(x_i-\mu_k)^2}{N_k},\qquad\pi_k=\frac{N_k}{n}$$

**Properties**
- The log-likelihood **never decreases** from one iteration to the next (proof sketch: Section 3.4); convergence is to a **local maximum** (or saddle point), not necessarily the global one.
- Depends on initialisation — a common practice is to initialise with K-Means; run several restarts.
- Can be slow near convergence; a component can collapse onto a single point (variance → 0), so a variance floor/regularisation is used.
- Gives **soft** (probabilistic) assignments and a full probability model of the data (density estimation).
- The number of components K must be chosen (e.g., by BIC/AIC or cross-validation).

**Relation to K-Means:** K-Means is a **special case of EM** for a mixture of spherical Gaussians with equal, fixed variance and equal weights, in which the E-step is made **hard** (γ = 0 or 1, assigning each point entirely to its nearest centroid) (Table 7.4, Section 3.5).

**Other applications of EM:** training **Hidden Markov Models** (Baum–Welch), learning **Bayesian networks with hidden variables / missing data** (Unit 8), image segmentation, topic models, **semi-supervised learning** (next section).

(Worked examples: Section 5, Examples 5 and 6.)

---

### 2.6 Semi-supervised Learning with EM

**Definition:** *Semi-supervised learning uses a small set of **labelled** examples together with a large set of **unlabelled** examples to build a better classifier than the labelled data alone could provide.* It lies between supervised and unsupervised learning (Unit 1).

**Motivation:** labels are expensive, unlabelled data is cheap; unlabelled data tells us about the distribution $P(\mathbf{x})$, which helps us place the decision boundary in low-density regions.

**Key idea of EM for semi-supervised learning (generative model, e.g., Naive Bayes):** treat the **class labels of the unlabelled examples as hidden variables** and use EM to estimate them. The labelled examples are used as they are (their class is known).

*Likelihood maximised:*
$$\ell(\theta)=\sum_{(x,y)\in D_l}\log P(x,y\mid\theta)\;+\;\sum_{x\in D_u}\log\sum_{c}P(x,c\mid\theta)$$

**Algorithm (EM with Naive Bayes, Nigam et al.)**
1. **Initialise:** train a classifier (e.g., Naive Bayes with smoothing) on the **labelled data only**.
2. **E-step:** use the current classifier to compute the class posterior $P(c\mid x,\theta)$ for every **unlabelled** example — a *probabilistic (soft) label*.
3. **M-step:** **retrain** the classifier on **all** data: labelled examples count fully (weight 1 for their true class); each unlabelled example counts fractionally for every class, with weight equal to its posterior probability. Use smoothing (Unit 8).
4. **Repeat** steps 2–3 until the parameters (or the likelihood) converge.
5. Use the final classifier for prediction.

**Remarks**
- Often needs far fewer labelled examples to reach the same accuracy (text classification, web pages).
- **Works well only if the model assumptions are correct**, i.e., the mixture components correspond to the classes. If they do not (e.g., a class contains several sub-topics, or the independence assumption is badly wrong), unlabelled data can **hurt** accuracy. A weight λ < 1 on the unlabelled data, or modelling several mixture components per class, can help.
- **Self-training** is the "hard" version: the unlabelled examples are given their single most probable label (like a hard E-step), then the classifier is retrained.
- Other semi-supervised approaches: co-training, graph-based label propagation, transductive SVM.

**Applications:** text/web-page classification, speech recognition, bioinformatics, medical imaging.

(Worked example: Section 5, Example 7.)

---

## 3. Mathematical Formulas and Derivations

### 3.1 Key formulas

| Formula | Purpose |
|---|---|
| $d(\mathbf{x},\mathbf{y})=\sqrt{\sum(x_i-y_i)^2}$ | Euclidean distance |
| $J=\sum_k\sum_{\mathbf{x}\in C_k}\lVert\mathbf{x}-\boldsymbol\mu_k\rVert^2$ | K-Means objective (SSE) |
| $\boldsymbol\mu_k=\frac{1}{\lvert C_k\rvert}\sum_{\mathbf{x}\in C_k}\mathbf{x}$ | Centroid update |
| $s=(b-a)/\max(a,b)$ | Silhouette coefficient |
| Single: $\min d$; complete: $\max d$; average: mean of $d$ | Linkage criteria |
| $p(x)=\sum_k\pi_k\mathcal{N}(x\mid\mu_k,\sigma_k^2)$ | Gaussian mixture density |
| $\gamma_{ik}=\pi_k\mathcal{N}(x_i\mid\mu_k,\sigma_k^2)/\sum_j\pi_j\mathcal{N}(x_i\mid\mu_j,\sigma_j^2)$ | EM E-step (responsibility) |
| $\mu_k=\sum\gamma_{ik}x_i/N_k$; $\sigma_k^2=\sum\gamma_{ik}(x_i-\mu_k)^2/N_k$; $\pi_k=N_k/n$ | EM M-step |
| $\ell(\theta)=\sum_i\log\sum_k\pi_k\mathcal{N}(x_i\mid\mu_k,\sigma_k^2)$ | Log-likelihood to maximise |

### 3.2 Why K-Means converges (and why the update uses the mean)

**Update step minimises J for fixed assignments.** For one cluster, minimise $f(\boldsymbol\mu)=\sum_{\mathbf{x}\in C}\lVert\mathbf{x}-\boldsymbol\mu\rVert^2$. Setting the gradient to zero:

$$\frac{\partial f}{\partial\boldsymbol\mu}=-2\sum_{\mathbf{x}\in C}(\mathbf{x}-\boldsymbol\mu)=0\ \Rightarrow\ \boldsymbol\mu=\frac{1}{\lvert C\rvert}\sum_{\mathbf{x}\in C}\mathbf{x}$$

so the **mean** is the minimiser (f is convex). **Assignment step minimises J for fixed centroids:** each point contributes $\lVert\mathbf{x}-\boldsymbol\mu_k\rVert^2$ to J, which is smallest when the point is assigned to its nearest centroid. Hence each step can only **decrease or keep** J. J is bounded below by 0 and there are only finitely many ways to partition n points, so the algorithm must stop after finitely many iterations — at a **local** minimum of J. ∎

### 3.3 Derivation of the GMM M-step (mean update)

Log-likelihood $\ell=\sum_i\log\sum_k\pi_k\mathcal{N}(x_i\mid\mu_k,\sigma_k^2)$. Differentiate with respect to $\mu_k$, using $\partial\mathcal{N}/\partial\mu_k=\mathcal{N}\cdot(x_i-\mu_k)/\sigma_k^2$:

$$\frac{\partial\ell}{\partial\mu_k}=\sum_i\underbrace{\frac{\pi_k\mathcal{N}(x_i\mid\mu_k,\sigma_k^2)}{\sum_j\pi_j\mathcal{N}(x_i\mid\mu_j,\sigma_j^2)}}_{\gamma_{ik}}\frac{x_i-\mu_k}{\sigma_k^2}=0\ \Rightarrow\ \mu_k=\frac{\sum_i\gamma_{ik}x_i}{\sum_i\gamma_{ik}}$$

A responsibility-weighted average — the same form as the K-Means centroid, but with **soft** weights. The updates for $\sigma_k^2$ (weighted variance) and $\pi_k=N_k/n$ (maximisation with the constraint $\sum\pi_k=1$ via a Lagrange multiplier) are obtained in the same way. ∎

### 3.4 Why EM never decreases the likelihood (sketch)

For any distribution $q(z)$ over the hidden variables, by **Jensen's inequality** (log is concave):

$$\log p(x\mid\theta)=\log\sum_zq(z)\frac{p(x,z\mid\theta)}{q(z)}\ \ge\ \sum_zq(z)\log\frac{p(x,z\mid\theta)}{q(z)}=\mathcal{L}(q,\theta)$$

- **E-step:** choose $q(z)=P(z\mid x,\theta^{(t)})$. Then the bound is **tight**: $\mathcal{L}(q,\theta^{(t)})=\log p(x\mid\theta^{(t)})$.
- **M-step:** choose $\theta^{(t+1)}$ to **maximise** $\mathcal{L}(q,\theta)$ (equivalent to maximising Q).

Therefore $\log p(x\mid\theta^{(t+1)})\ge\mathcal{L}(q,\theta^{(t+1)})\ge\mathcal{L}(q,\theta^{(t)})=\log p(x\mid\theta^{(t)})$: the likelihood is **non-decreasing**. ∎ (Verified numerically in Example 5: log-likelihood −21.37 → −7.01 → −6.95.)

### 3.5 K-Means as a special case of EM

Take a GMM with equal weights $\pi_k=1/K$, identical spherical variances $\sigma^2$ and means $\mu_k$. The responsibility is $\gamma_{ik}\propto\exp\!\big(-\lVert x_i-\mu_k\rVert^2/2\sigma^2\big)$. As $\sigma^2\to0$, the component with the smallest distance gets $\gamma_{ik}\to1$ and all others $\to0$: the E-step becomes the **hard assignment to the nearest centroid**, and the M-step $\mu_k=\sum\gamma_{ik}x_i/N_k$ becomes the **mean of the assigned points** — exactly K-Means. ∎

### 3.6 Semi-supervised EM (Naive Bayes, counts with smoothing)

With posteriors $\gamma_{ic}=P(c\mid x_i)$ for unlabelled points ($\gamma_{ic}=1$ for the true class of a labelled point), the M-step uses **expected counts**:

$$N_c=\sum_i\gamma_{ic},\quad P(c)=\frac{N_c+1}{N+|C|},\quad P(x=v\mid c)=\frac{\sum_i\gamma_{ic}[x_i=v]+1}{N_c+k}$$

i.e., ordinary Naive Bayes estimation (Unit 8, with Laplace smoothing) but with fractional counts.

### 3.7 Complexity summary

| Algorithm | Time | Memory |
|---|---|---|
| K-Means | O(n·K·d·t) | O(n·d + K·d) |
| HAC (naive / priority queue) | O(n³) / O(n² log n) | O(n²) |
| EM for GMM | O(n·K·d²·t) (full covariance); O(n·K·d·t) (diagonal) | O(n·K) responsibilities |

---

## 4. Diagrams and Visual Representations

### 4.1 Taxonomy of clustering methods

```mermaid
flowchart TD
    U[Unsupervised learning] --> C[Clustering]
    U --> D[Dimensionality reduction]
    U --> A[Association rules]
    C --> P[Partitional]
    C --> H[Hierarchical]
    C --> M[Model-based]
    C --> DB[Density-based]
    P --> KM[K-Means / K-Medoids]
    H --> AG[Agglomerative]
    H --> DV[Divisive]
    M --> EM[Gaussian mixture with EM]
    DB --> DBS[DBSCAN]
```

### 4.2 Good clustering – high intra-cluster similarity, low inter-cluster similarity

```
      Cluster 1            Cluster 2            Cluster 3
     . . .  .              o  o  o               + + +
    . . . .               o  o o  o             + + + +
     .  . .                o  o                   + +
   (points close together inside a cluster; large gaps between clusters)
```

### 4.3 Hierarchical agglomerative clustering – dendrogram (points 1, 2, 6, 8, 15; single linkage)

```
 distance
   7 |            +-----------------------------+
     |            |                             |
   4 |      +-----+-----+                       |
     |      |           |                       |
   2 |      |        +--+--+                    |
   1 |   +--+--+     |     |                    |
     |   |     |     |     |                    |
     +---1-----2-----6-----8--------------------15---  points
   Merges (bottom up): (1,2) at 1 -> (6,8) at 2 -> {1,2}+{6,8} at 4 -> +15 at 7
   Cut at height 5 -> 2 clusters: {1,2,6,8} and {15}
```

### 4.4 Linkage criteria – distance between clusters A and B

```
   Single link: shortest        Complete link: longest        Average link: mean of all
   pair                          pair                          pairs
   A: o  o  o----o  B: o  o     A: o--------------o  B        A: o  o   B: o  o
        (nearest points)        (farthest points)              (all pair distances averaged)
```

### 4.5 K-Means flowchart

```mermaid
flowchart TD
    A[Choose K and initial centroids] --> B[Assign each point to the nearest centroid]
    B --> C[Recompute each centroid as the mean of its points]
    C --> D{Assignments unchanged or J converged?}
    D -- No --> B
    D -- Yes --> E[Output clusters and centroids]
```

### 4.6 K-Means iterations on the example of Section 5 (K = 2)

```
 y                              Iteration 1                  Iteration 2 / final
 4 |            D(5,4)           centroids: m1=(1,1)          centroids: m1=(1.5,1)
 3 |        C(4,3)                          m2=(2,1)                      m2=(4.5,3.5)
 2 |                             C1={A}, C2={B,C,D}           C1={A,B}, C2={C,D}
 1 | A(1,1) B(2,1)               new m1=(1,1)                 no change -> stop
 0 +----------------- x         new m2=(3.67,2.67)           SSE: 9.33 -> 1.5
     1  2  3  4  5
```

### 4.7 Elbow method for choosing K

```
 SSE |\
     | \
     |  \
     |   '-.
     |      '-._ __ ___        <- the "elbow": adding more clusters
     |           ' ---------      brings little further decrease
     +------------------------- K
       1   2   3   4   5   6      (here the best K is at the bend, K = 3)
```

### 4.8 Gaussian mixture – soft assignment (1-D)

```
 p(x)
   |   ___            ___
   |  /   \          /   \         Component 1 (mean mu1)  and Component 2 (mean mu2)
   | /     \        /     \        Point at the overlap region (marked ^) belongs to both:
   |/       \_    _/       \       gamma_i1 = 0.5, gamma_i2 = 0.5  (soft clustering)
   +----------^-^-----------> x
```

### 4.9 EM algorithm flowchart

```mermaid
flowchart TD
    A[Initialise parameters: means, variances, weights] --> B[E-step: compute responsibilities gamma_ik]
    B --> C[M-step: update means, variances and weights using gamma]
    C --> D[Compute log-likelihood]
    D --> E{Converged?}
    E -- No --> B
    E -- Yes --> F[Final model and soft cluster assignments]
```

### 4.10 Semi-supervised learning with EM

```mermaid
flowchart TD
    L[Few labelled examples] --> T[Train classifier on labelled data]
    T --> E["E-step: probabilistically label the unlabelled data (posterior P of c given x)"]
    U[Many unlabelled examples] --> E
    E --> M["M-step: retrain on labelled data plus fractionally labelled unlabelled data"]
    M --> Q{Converged?}
    Q -- No --> E
    Q -- Yes --> F[Final classifier]
```

---

## 5. Solved Examples

### Example 1 – Distance and similarity measures

**Problem:** For $\mathbf{x}=(1,2)$, $\mathbf{y}=(4,6)$ find the Euclidean and Manhattan distances. Find the cosine similarity of $\mathbf{u}=(1,0,1)$ and $\mathbf{v}=(1,1,0)$.

**Solution:**
- Euclidean: $\sqrt{(4-1)^2+(6-2)^2}=\sqrt{9+16}=\mathbf{5}$; Manhattan: $3+4=\mathbf{7}$.
- Cosine: $\mathbf{u}\cdot\mathbf{v}=1$; $\lVert\mathbf{u}\rVert=\lVert\mathbf{v}\rVert=\sqrt2$ → $\cos=1/2=\mathbf{0.5}$, cosine distance $=1-0.5=\mathbf{0.5}$.

### Example 2 – Hierarchical agglomerative clustering (single, complete and average linkage)

**Problem:** Cluster the one-dimensional points 1, 2, 6, 8, 15 (distance = absolute difference).

**Solution:** Smallest distances: d(1,2) = 1, d(6,8) = 2.

| Step | Merge | Single link height | Complete link height | Average link height |
|---|---|---|---|---|
| 1 | {1} + {2} | 1 | 1 | 1 |
| 2 | {6} + {8} | 2 | 2 | 2 |
| 3 | {1,2} + {6,8} | min = |2−6| = **4** | max = |1−8| = **7** | (5+7+4+6)/4 = **5.5** |
| 4 | {1,2,6,8} + {15} | min = |8−15| = **7** | max = |1−15| = **14** | (14+13+9+7)/4 = **10.75** |

- The merge order is the same here, but the **heights differ** with the linkage.
- **Dendrogram** (single link): diagram 4.3. Cutting between heights 4 and 7 gives **2 clusters: {1, 2, 6, 8} and {15}** (15 is an outlier).
- Number of merges for n = 5 points: n − 1 = **4**.

### Example 3 – K-Means (K = 2) on four 2-D points

**Data:** A = (1,1), B = (2,1), C = (4,3), D = (5,4). **Initial centroids:** $\mu_1=A=(1,1)$, $\mu_2=B=(2,1)$.

**Iteration 1 – assignment (Euclidean distance):**

| Point | d to μ₁ (1,1) | d to μ₂ (2,1) | Cluster |
|---|---|---|---|
| A (1,1) | 0 | 1 | 1 |
| B (2,1) | 1 | 0 | 2 |
| C (4,3) | √13 = 3.606 | √8 = 2.828 | 2 |
| D (5,4) | 5 | √18 = 4.243 | 2 |

*Update:* $\mu_1=(1,1)$; $\mu_2=\big(\frac{2+4+5}{3},\frac{1+3+4}{3}\big)=(3.667,\,2.667)$. SSE = 9.333.

**Iteration 2 – assignment:**

| Point | d to μ₁ (1,1) | d to μ₂ (3.667, 2.667) | Cluster |
|---|---|---|---|
| A | 0 | 3.145 | 1 |
| B | 1 | 2.357 | **1** (changed) |
| C | 3.606 | 0.471 | 2 |
| D | 5 | 1.886 | 2 |

*Update:* $\mu_1=(1.5,\,1)$; $\mu_2=(4.5,\,3.5)$. SSE = 1.5.

**Iteration 3 – assignment:** A, B are nearest to μ₁ (0.5 each); C, D are nearest to μ₂ (0.707 each). **No change → converged.**

**Result:** clusters **{A, B}** and **{C, D}**; centroids (1.5, 1) and (4.5, 3.5); final SSE $J=0.25+0.25+0.5+0.5=\mathbf{1.5}$. (Mean silhouette ≈ 0.68.)

### Example 4 – Silhouette coefficient

**Problem:** A point has average distance a = 2 to its own cluster and b = 5 to the nearest other cluster. Another point has a = 4 and b = 3. Find their silhouettes.

**Solution:** $s_1=\frac{5-2}{5}=\mathbf{0.6}$ (well clustered); $s_2=\frac{3-4}{4}=\mathbf{-0.25}$ (negative: the point is probably in the wrong cluster, as the nearest other cluster is closer than its own).

### Example 5 – EM for a two-component 1-D Gaussian mixture

**Problem:** Data x = {1, 2, 8, 9}. Assume two Gaussians with known variance σ² = 1 and equal weights 0.5; learn only the means. Initial means $\mu_1=0$, $\mu_2=5$.

**E-step** (equal weights and variance, so $\gamma_{i1}=\dfrac{1}{1+\exp\{[(x_i-\mu_1)^2-(x_i-\mu_2)^2]/2\}}$):

| x | $(x-\mu_1)^2$ | $(x-\mu_2)^2$ | $\gamma_{i1}$ | $\gamma_{i2}$ |
|---|---|---|---|---|
| 1 | 1 | 16 | 0.99945 | 0.00055 |
| 2 | 4 | 9 | 0.92414 | 0.07586 |
| 8 | 64 | 9 | ≈ 0 | ≈ 1 |
| 9 | 81 | 16 | ≈ 0 | ≈ 1 |

**M-step:**
- $\mu_1=\dfrac{0.99945(1)+0.92414(2)}{0.99945+0.92414}=\dfrac{2.8475}{1.9236}=\mathbf{1.480}$
- $\mu_2=\dfrac{0.00055(1)+0.07586(2)+8+9}{0.00055+0.07586+1+1}=\dfrac{17.1523}{2.0764}=\mathbf{8.260}$

**Iteration 2:** the responsibilities become (almost exactly) 1 and 0 → $\mu_1=\frac{1+2}{2}=\mathbf{1.5}$, $\mu_2=\frac{8+9}{2}=\mathbf{8.5}$ — converged.

**Log-likelihood** (never decreases): −21.37 (initial) → −7.01 → −6.95 (final) ✔. If the variances and weights are also learned, EM converges to $\mu=(1.5,8.5)$, $\sigma^2=(0.25,0.25)$, $\pi=(0.5,0.5)$.

### Example 6 – M-step of a Gaussian mixture from given responsibilities

**Problem:** x = (1, 2, 8, 9) with responsibilities of component 1: γ = (0.9, 0.8, 0.1, 0.2). Find $N_1$, $\mu_1$, $\sigma_1^2$, $\pi_1$.

**Solution:**
- $N_1=0.9+0.8+0.1+0.2=\mathbf{2.0}$; $\pi_1=2.0/4=\mathbf{0.5}$
- $\mu_1=\dfrac{0.9(1)+0.8(2)+0.1(8)+0.2(9)}{2.0}=\dfrac{5.1}{2.0}=\mathbf{2.55}$
- $\sigma_1^2=\dfrac{0.9(1-2.55)^2+0.8(2-2.55)^2+0.1(8-2.55)^2+0.2(9-2.55)^2}{2.0}=\dfrac{2.162+0.242+2.970+8.321}{2.0}=\dfrac{13.695}{2.0}=\mathbf{6.85}$

### Example 7 – Semi-supervised EM with a Naive Bayes classifier

**Problem:** Binary feature x, classes + and −. Labelled data: (x = 1, +) and (x = 0, −). Unlabelled data: x = 1, x = 1, x = 0. Use Laplace smoothing.

**Initialisation (labelled data only):**
- $P(+)=\frac{1+1}{2+2}=0.5$; $P(x=1\mid+)=\frac{1+1}{1+2}=0.667$; $P(x=1\mid-)=\frac{0+1}{1+2}=0.333$.

**E-step (posterior of + for the unlabelled points):**
- x = 1: $P(+\mid x=1)=\dfrac{0.667(0.5)}{0.667(0.5)+0.333(0.5)}=\mathbf{0.667}$ (twice); x = 0: $P(+\mid x=0)=\dfrac{0.333(0.5)}{0.333(0.5)+0.667(0.5)}=\mathbf{0.333}$.

**M-step (expected counts):**
- $N_+=1+(0.667+0.667+0.333)=\mathbf{2.667}$; $N_-=1+(0.333+0.333+0.667)=\mathbf{2.333}$ (total 5).
- Expected count of "x = 1" in +: $1+0.667+0.667=2.333$; in −: $0+0.333+0.333=0.667$.
- $P(+)=\frac{2.667+1}{5+2}=\mathbf{0.524}$; $P(x=1\mid+)=\frac{2.333+1}{2.667+2}=\mathbf{0.714}$; $P(x=1\mid-)=\frac{0.667+1}{2.333+2}=\mathbf{0.385}$.

The parameters moved (0.667 → 0.714 and 0.333 → 0.385) because the unlabelled data changed the estimates. Repeating E and M steps converges after a few iterations to about $P(+)=0.527$, $P(x=1\mid+)=0.714$, $P(x=1\mid-)=0.383$.

---

## 6. Algorithms and Python Implementation

### 6.1 Hierarchical agglomerative clustering (pseudocode)

```
HAC(points, linkage)
  clusters <- { {x1}, {x2}, ..., {xn} }
  D <- distance matrix between all clusters
  while |clusters| > 1:
      (Ci, Cj) <- pair of clusters with the smallest distance D[Ci][Cj]
      Cnew <- Ci union Cj ;  record the merge and its height
      remove Ci, Cj ; add Cnew
      update D: distance(Cnew, Ck) by single / complete / average rule for every other Ck
  return the dendrogram (cut at the desired height to get k clusters)
```

**Dry run:** Example 2. **Complexity:** O(n³) naive, O(n² log n) with a heap; O(n²) memory.

### 6.2 K-Means (pseudocode)

```
KMeans(X, K)
  choose K initial centroids mu_1..mu_K (random data points or K-Means++)
  repeat
      for each x in X:    label(x) <- argmin_k || x - mu_k ||^2        (assignment)
      for each k:         mu_k <- mean of all x with label(x) = k      (update)
  until labels do not change (or max iterations)
  return labels, centroids
```

**Dry run:** Example 3. **Complexity:** O(n·K·d·t).

### 6.3 EM for a Gaussian mixture (pseudocode)

```
EM_GMM(X, K)
  initialise pi_k, mu_k, sigma_k^2   (e.g., from K-Means)
  repeat
      E-step:  gamma[i][k] <- pi_k N(x_i | mu_k, var_k) / sum_j pi_j N(x_i | mu_j, var_j)
      M-step:  N_k   <- sum_i gamma[i][k]
               mu_k  <- sum_i gamma[i][k] * x_i / N_k
               var_k <- sum_i gamma[i][k] * (x_i - mu_k)^2 / N_k
               pi_k  <- N_k / n
  until log-likelihood changes by less than a small threshold
```

**Dry run:** Examples 5 and 6.

### 6.4 Semi-supervised EM with Naive Bayes (pseudocode)

```
SemiSupervisedEM(Labelled Dl, Unlabelled Du)
  theta <- NaiveBayes trained on Dl only (with smoothing)
  repeat
      E-step: for each x in Du compute posterior gamma(x, c) = P(c | x, theta)
      M-step: theta <- NaiveBayes re-estimated from expected counts:
                 each labelled x counts 1 for its class
                 each unlabelled x counts gamma(x, c) for every class c
  until theta (or the likelihood) stops changing
  return classifier theta
```

**Dry run:** Example 7.

### 6.5 Python – K-Means from scratch and with scikit-learn

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

X = np.array([[1, 1], [2, 1], [4, 3], [5, 4]], float)
mu = X[:2].copy()                                  # initial centroids A and B

while True:
    labels = np.linalg.norm(X[:, None] - mu[None], axis=2).argmin(axis=1)    # assignment
    new_mu = np.array([X[labels == k].mean(axis=0) for k in range(2)])       # update
    if np.allclose(new_mu, mu):
        break
    mu = new_mu
print(labels, mu)            # [0 0 1 1]  [[1.5 1. ] [4.5 3.5]]

km = KMeans(n_clusters=2, init=X[:2], n_init=1).fit(X)
print(km.inertia_)                       # 1.5  (SSE)
print(silhouette_score(X, km.labels_))   # about 0.68

# elbow method on a larger dataset X_big:  [KMeans(k).fit(X_big).inertia_ for k in range(1, 10)]
```

### 6.6 Python – hierarchical clustering and dendrogram (SciPy)

```python
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram

pts = np.array([[1], [2], [6], [8], [15]], float)
for method in ("single", "complete", "average"):
    print(method, linkage(pts, method)[:, 2])      # merge heights
# single   [1. 2. 4. 7.]      complete [ 1.  2.  7. 14.]      average [ 1.   2.   5.5  10.75]

Z = linkage(pts, "single")
print(fcluster(Z, t=2, criterion="maxclust"))      # 2 clusters: {1,2,6,8} and {15}
# dendrogram(Z)  # draws the tree with matplotlib
```

### 6.7 Python – EM for a 1-D Gaussian mixture from scratch

```python
import numpy as np

x  = np.array([1, 2, 8, 9], float)
pi = np.array([0.5, 0.5]); mu = np.array([0.0, 5.0]); var = np.array([1.0, 1.0])
normal = lambda x, m, v: np.exp(-(x - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)

for _ in range(30):
    r = np.array([pi[k] * normal(x, mu[k], var[k]) for k in range(2)])
    r /= r.sum(axis=0)                                   # E-step: responsibilities
    Nk  = r.sum(axis=1)                                  # M-step
    mu  = (r * x).sum(axis=1) / Nk
    var = (r * (x - mu[:, None]) ** 2).sum(axis=1) / Nk
    pi  = Nk / len(x)
print(mu, var, pi)       # [1.5 8.5] [0.25 0.25] [0.5 0.5]

# same with scikit-learn
from sklearn.mixture import GaussianMixture
g = GaussianMixture(2, random_state=0, means_init=[[0], [5]]).fit(x.reshape(-1, 1))
print(g.means_.ravel(), g.weights_)                      # [1.5 8.5] [0.5 0.5]
print(g.predict_proba([[5.0]]))                          # soft assignment for a new point
```

### 6.8 Python – one semi-supervised EM iteration (Example 7)

```python
labelled   = [(1, 1), (0, 0)]            # (x, class) with class 1 = '+'
unlabelled = [1, 1, 0]

# initial parameters from labelled data (Laplace smoothing)
p_pos, px_pos, px_neg = 0.5, 2/3, 1/3

# E-step: posterior of '+' for each unlabelled point
post = lambda x: (p_pos * (px_pos if x else 1 - px_pos)) / (
                  p_pos * (px_pos if x else 1 - px_pos) + (1 - p_pos) * (px_neg if x else 1 - px_neg))
gamma = [post(x) for x in unlabelled]                    # [0.667, 0.667, 0.333]

# M-step: expected counts
Np = 1 + sum(gamma);  Nn = 1 + sum(1 - g for g in gamma)
c1p = 1 + sum(g for g, x in zip(gamma, unlabelled) if x == 1)
c1n = 0 + sum(1 - g for g, x in zip(gamma, unlabelled) if x == 1)
print((Np + 1) / (Np + Nn + 2), (c1p + 1) / (Np + 2), (c1n + 1) / (Nn + 2))   # 0.524 0.714 0.385
```

*(The values in the comments were verified by running the code.)*

---

## 7. Comparison Tables

### 7.1 Supervised vs Unsupervised vs Semi-supervised learning

| Basis | Supervised | Unsupervised | Semi-supervised |
|---|---|---|---|
| Data | All labelled | No labels | Few labelled + many unlabelled |
| Goal | Predict labels | Find structure | Better prediction using both |
| Tasks | Classification, regression | Clustering, density estimation | Classification with scarce labels |
| Example | Spam filter | Customer segmentation | Web-page classification with EM |

### 7.2 K-Means vs Hierarchical clustering

| Basis | K-Means | Hierarchical (agglomerative) |
|---|---|---|
| Output | Flat partition into K clusters | Dendrogram (hierarchy) |
| K required in advance | **Yes** | No (cut the tree later) |
| Complexity | O(n·K·d·t) – scalable | O(n³) / O(n² log n) – small data |
| Determinism | Depends on random initialisation | Deterministic |
| Cluster shape | Spherical, similar size | Depends on linkage (single: elongated) |
| Undo mistakes | Re-assigns points each iteration | **Never** (greedy merges) |
| Outliers | Sensitive | Single link sensitive, others less |

### 7.3 Linkage criteria

| Linkage | Distance | Strength | Weakness |
|---|---|---|---|
| Single | Minimum | Elongated/non-convex clusters | Chaining effect, noise |
| Complete | Maximum | Compact clusters | Outliers, breaks big clusters |
| Average | Mean of pairs | Balanced, robust | More computation |
| Ward | Increase in SSE | Compact clusters, like K-Means | Assumes spherical clusters |

### 7.4 K-Means vs EM (Gaussian mixture)

| Basis | K-Means | EM for GMM |
|---|---|---|
| Assignment | **Hard** (0/1) | **Soft** (probabilities γ) |
| Cluster model | Centroid only | Mean, variance (covariance) and weight |
| Cluster shape | Spherical | Elliptical (with covariances) |
| Objective | Minimise SSE | Maximise likelihood |
| Speed | Faster | Slower per iteration |
| Relation | Special case of EM (σ² → 0, equal weights) | General |

### 7.5 K-Means vs K-Medoids

| Basis | K-Means | K-Medoids |
|---|---|---|
| Centre | Mean (may not be a data point) | An actual data point |
| Outliers | Sensitive | Robust |
| Distances | Euclidean mainly | Any |
| Cost | Cheaper | More expensive |

### 7.6 Hard vs Soft clustering

| Hard | Soft |
|---|---|
| Each point in exactly one cluster | Each point has a membership probability in every cluster |
| K-Means, HAC | EM/GMM, fuzzy C-means |

---

## 8. Exam Questions and Answers

### 2-Mark Questions

**Q1. What is unsupervised learning?**
Learning from data without labels or target outputs; the algorithm discovers patterns or structure (e.g., clusters) by itself.

**Q2. Define clustering.**
Partitioning data into groups so that objects in the same cluster are similar and objects in different clusters are dissimilar.

**Q3. What is a dendrogram?**
A tree diagram showing the sequence of merges (or splits) in hierarchical clustering, with the merge distance as the height.

**Q4. Name the linkage criteria of hierarchical clustering.**
Single (minimum distance), complete (maximum), average, centroid and Ward linkage.

**Q5. What is the objective function of K-Means?**
The sum of squared distances of the points from their cluster centroids: $J=\sum_k\sum_{\mathbf{x}\in C_k}\lVert\mathbf{x}-\boldsymbol\mu_k\rVert^2$.

**Q6. Why does K-Means converge?**
Each assignment and update step decreases (or keeps) the objective J, J is bounded below, and the number of partitions is finite; it converges to a local minimum.

**Q7. How is the number of clusters K chosen?**
Using the elbow method (SSE vs K), the silhouette score, or domain knowledge.

**Q8. What is the role of the E-step and M-step in EM?**
E-step: estimate the hidden variables (responsibilities) using the current parameters; M-step: re-estimate the parameters by maximum likelihood using those estimates.

**Q9. What is a responsibility in a Gaussian mixture model?**
The posterior probability $\gamma_{ik}=P(z_i=k\mid x_i)$ that component k generated point $x_i$.

**Q10. What is semi-supervised learning?**
Learning from a small amount of labelled data together with a large amount of unlabelled data.

**Q11. Why is K-Means called a special case of EM?**
Because with equal spherical variances (σ² → 0) and equal weights the E-step reduces to hard assignment to the nearest centroid and the M-step to the mean — exactly K-Means.

**Q12. State two disadvantages of K-Means.**
K must be specified in advance; sensitive to initialisation and outliers; assumes spherical clusters of similar size.

---

### 5-Mark Questions

**Q1. Explain learning from unclassified data and the main tasks of unsupervised learning.**
*Answer:* Definition (no labels) → tasks (clustering, density estimation, dimensionality reduction, association rules, anomaly detection) → why unlabelled learning is useful → distance/similarity measures table (Euclidean, Manhattan, cosine, Hamming) → need to scale the features.

**Q2. What is clustering? Explain the types of clustering and how a clustering is evaluated.**
*Answer:* Definition (high intra-, low inter-cluster similarity) → taxonomy (diagram 4.1: partitional, hierarchical, density, model-based; hard vs soft) → internal measures (SSE, silhouette $s=(b-a)/\max(a,b)$) and external measures → elbow method → applications.

**Q3. Explain hierarchical agglomerative clustering with its algorithm and linkage methods.**
*Answer:* Bottom-up idea → steps (distance matrix, merge closest, update, repeat, cut dendrogram) → single, complete, average linkage (Table 7.3) → dendrogram (diagram 4.3) → complexity O(n³) → numerical (Example 2).

**Q4. Explain the K-Means algorithm. Why does it converge to a local minimum?**
*Answer:* Objective J → steps (diagram 4.5) → convergence argument (Section 3.2: mean minimises SSE, nearest centroid minimises J) → role of initialisation (K-Means++) → complexity → pros and cons.

**Q5. Explain the EM algorithm for a mixture of Gaussians.**
*Answer:* Hidden variable problem → model $p(x)=\sum\pi_k\mathcal{N}$ → E-step (γ formula) → M-step (μ, σ², π formulas) → likelihood never decreases, local maximum → flowchart 4.9 → soft clustering.

**Q6. Differentiate between K-Means and EM.**
*Answer:* Reproduce Table 7.4 (hard vs soft, centroid vs full Gaussian model, objective, shape, special-case relation).

**Q7. Explain semi-supervised learning using EM with a Naive Bayes classifier.**
*Answer:* Motivation → labels of unlabelled data as hidden variables → algorithm (train on labelled, E-step posteriors, M-step retrain with fractional counts, repeat) → diagram 4.10 → example (Example 7) → when it helps or hurts.

---

### 10-Mark Questions

**Q1. Explain the K-Means algorithm in detail. Apply it to the points A(1,1), B(2,1), C(4,3), D(5,4) with K = 2 and initial centroids A and B.**

*Answer outline:*
1. **Objective** J and algorithm (assignment and update steps; flowchart 4.5).
2. **Numerical:** Example 3 — iteration 1: C1 = {A}, C2 = {B, C, D}, μ₂ = (3.667, 2.667); iteration 2: B moves to C1, centroids (1.5, 1) and (4.5, 3.5); iteration 3 no change; SSE 1.5.
3. **Convergence proof** (3.2), local minimum, initialisation (K-Means++), choosing K (elbow, silhouette).
4. **Complexity** O(n·K·d·t); advantages, disadvantages; K-Medoids/variants.

**Q2. Explain hierarchical agglomerative clustering. Perform single-link and complete-link clustering of the points 1, 2, 6, 8, 15 and draw the dendrogram.**

*Answer outline:*
1. Algorithm (steps 1–5, pseudocode 6.1); linkage definitions (Table 7.3, diagram 4.4).
2. **Numerical:** Example 2 — merge heights single 1, 2, 4, 7; complete 1, 2, 7, 14; average 1, 2, 5.5, 10.75.
3. **Dendrogram** (diagram 4.3) and cutting to get clusters ({1,2,6,8}, {15}).
4. Complexity O(n³), no need for K, greedy/irreversible; comparison with K-Means (Table 7.2).

**Q3. Explain the Expectation Maximization algorithm. Derive the E- and M-step updates for a Gaussian mixture, show that EM does not decrease the likelihood, and explain how K-Means relates to EM.**

*Answer outline:*
1. **Latent-variable problem;** general EM (E: posterior of hidden variables / Q function; M: maximise Q).
2. **GMM:** model, E-step $\gamma_{ik}$, M-step formulas; derivation of $\mu_k$ (Section 3.3).
3. **Monotonic increase** via Jensen's inequality (Section 3.4); local maximum, initialisation.
4. **Numerical:** Example 5 (μ = 0, 5 → 1.48, 8.26 → 1.5, 8.5; log-likelihood −21.37 → −7.01 → −6.95) or Example 6.
5. **K-Means as a special case** (3.5, Table 7.4); other uses (HMM, Bayesian networks with hidden variables).

**Q4. What is semi-supervised learning? Explain how EM can use unlabelled data to improve a Naive Bayes classifier. Illustrate with an example and discuss when it fails.**

*Answer outline:*
1. **Definition and motivation** (costly labels, cheap unlabelled data).
2. **Generative model with hidden labels;** likelihood of labelled + unlabelled data (Section 2.6).
3. **Algorithm** (6.4) with flowchart 4.10: initialise on labelled data → E-step posteriors → M-step fractional counts → repeat.
4. **Numerical:** Example 7 (posteriors 0.667/0.333; new parameters 0.524, 0.714, 0.385).
5. **Remarks:** needs the model assumptions to hold; can hurt otherwise; weight λ for unlabelled data; self-training as the hard version; other approaches (co-training, label propagation).

---

### Numerical Questions

**N1.** Find the Euclidean and Manhattan distances between (1, 2) and (4, 6), and the cosine similarity between (1, 0, 1) and (1, 1, 0).

*Solution:* Euclidean = $\sqrt{9+16}=\mathbf{5}$; Manhattan = $3+4=\mathbf{7}$; cosine = $1/(\sqrt2\sqrt2)=\mathbf{0.5}$.

**N2.** Cluster the points 1, 2, 6, 8, 15 using complete linkage. Give the merge heights.

*Solution:* {1,2} at 1; {6,8} at 2; {1,2}+{6,8} at $\max(7)$ = **7**; +{15} at $\max(14)$ = **14**. Heights: 1, 2, 7, 14.

**N3.** Points (2,2), (3,3), (8,8), (9,9), K = 2, initial centroids (2,2) and (9,9). Perform K-Means and find the SSE.

*Solution:* Assignment: (2,2),(3,3) → C1; (8,8),(9,9) → C2. Centroids: (2.5, 2.5) and (8.5, 8.5). Reassignment gives no change → converged. SSE $=2(0.5)+2(0.5)=\mathbf{2.0}$ (each point is 0.5 away squared: $0.25+0.25$).

**N4.** Compute the silhouette value for a point with a = 2, b = 5; and for a = 4, b = 3.

*Solution:* $(5-2)/5=\mathbf{0.6}$; $(3-4)/4=\mathbf{-0.25}$.

**N5.** In a two-component mixture with $\pi_1=0.4$, $\pi_2=0.6$, a point has densities $\mathcal{N}(x\mid1)=0.2$ and $\mathcal{N}(x\mid2)=0.1$. Find the responsibilities.

*Solution:* $\gamma_1=\dfrac{0.4(0.2)}{0.4(0.2)+0.6(0.1)}=\dfrac{0.08}{0.14}=\mathbf{0.571}$; $\gamma_2=\mathbf{0.429}$.

**N6.** For x = (1, 2, 8, 9) and component-1 responsibilities (0.9, 0.8, 0.1, 0.2), find $\mu_1$ and $\pi_1$.

*Solution:* $N_1=2.0$; $\mu_1=(0.9+1.6+0.8+1.8)/2.0=\mathbf{2.55}$; $\pi_1=2.0/4=\mathbf{0.5}$.

**N7.** A Naive Bayes model has P(+) = 0.4, $P(x=1\mid+)=0.9$, $P(x=1\mid-)=0.3$. Find the posterior $P(+\mid x=1)$ for an unlabelled example (the E-step).

*Solution:* $\dfrac{0.9(0.4)}{0.9(0.4)+0.3(0.6)}=\dfrac{0.36}{0.54}=\mathbf{0.667}$.

**N8.** How many merges does agglomerative clustering perform on 6 points, and what is the naive time complexity for n = 1000?

*Solution:* n − 1 = **5** merges; naive complexity O(n³) = about **10⁹** operations for n = 1000.

---

## 9. Unit Revision

### Important definitions

- **Unsupervised learning:** learning from unlabelled data. **Clustering:** grouping similar objects.
- **HAC:** bottom-up merging of the closest clusters; result = dendrogram.
- **K-Means:** partition into K clusters by iterating nearest-centroid assignment and mean update.
- **EM:** iterative ML estimation with hidden variables (E-step: responsibilities; M-step: parameters).
- **Semi-supervised learning:** few labelled + many unlabelled examples.

### Important formulas

- $J=\sum_k\sum_{\mathbf{x}\in C_k}\lVert\mathbf{x}-\boldsymbol\mu_k\rVert^2$; $\boldsymbol\mu_k=$ mean of cluster
- Single: min, complete: max, average: mean pairwise distance
- Silhouette $s=(b-a)/\max(a,b)$
- $\gamma_{ik}=\dfrac{\pi_k\mathcal{N}(x_i\mid\mu_k,\sigma_k^2)}{\sum_j\pi_j\mathcal{N}(x_i\mid\mu_j,\sigma_j^2)}$; $\mu_k=\dfrac{\sum\gamma_{ik}x_i}{N_k}$; $\sigma_k^2=\dfrac{\sum\gamma_{ik}(x_i-\mu_k)^2}{N_k}$; $\pi_k=\dfrac{N_k}{n}$

### Important diagrams

Clustering taxonomy; dendrogram with merge heights; linkage types; K-Means flowchart and iterations; elbow curve; overlapping Gaussians (soft assignment); EM flowchart; semi-supervised EM loop.

### Important algorithms

HAC; K-Means (Lloyd); EM for GMM; semi-supervised EM (Naive Bayes).

### Quick revision points

- K-Means: always converges, but to a **local** minimum; run several times; K-Means++.
- HAC: n − 1 merges; O(n³); no K needed; merges cannot be undone.
- Single link → chaining; complete link → compact clusters.
- EM: **likelihood never decreases**; soft assignments; K-Means = hard EM with equal spherical variance.
- Semi-supervised EM works only when mixture components match the classes.
- Standardise features before clustering.

### Common mistakes to avoid

- Updating centroids before all points are assigned (do assignment for all points first).
- Forgetting to recompute **all** distances in the next iteration.
- Taking the median instead of the **mean** as the K-Means centroid.
- Using complete-link heights when single link is asked (and vice versa).
- Forgetting that responsibilities must sum to 1 over the components for each point.
- Believing EM or K-Means finds the global optimum.
- Not stating the **stopping criterion**.
- Using the unlabelled posteriors as hard labels in EM (EM uses fractional counts).

---

## 10. Final Syllabus Checklist

| # | Syllabus Topic | Covered |
|---|---|---|
| 1 | Learning from Unclassified Data | ✅ (2.1) |
| 2 | Clustering | ✅ (2.2) |
| 3 | Hierarchical Agglomerative Clustering | ✅ (2.3) |
| 4 | K-Means Partitional Clustering | ✅ (2.4) |
| 5 | Expectation Maximization (EM) | ✅ (2.5) |
| 6 | Semi-supervised Learning with EM | ✅ (2.6) |

**All topics of Unit 9 are covered.**
