# Unit 4 – Decision Tree Learning

> **Syllabus:** Representing Concepts as Decision Trees · Recursive Induction of Decision Trees · Choosing the Best Splitting Attribute · Entropy and Information Gain · Searching for Simple Trees and Computational Complexity · Overfitting, Noisy Data and Pruning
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

A **decision tree** is a supervised learning model that makes predictions by asking a sequence of questions about the input attributes, much like a flowchart or the game "20 questions". Each question splits the data into smaller groups until a decision (class label) can be made.

**Why it matters:** Decision trees are easy to understand, need little data preparation, handle both numeric and categorical attributes, and are the building blocks of powerful **ensemble methods** (Random Forest, Boosting — Unit 5).

**Overview of topics**

| Topic | One-line summary |
|---|---|
| Representing concepts as trees | Internal nodes test attributes, leaves give classes |
| Recursive induction | Build the tree top-down by repeatedly splitting (ID3) |
| Best splitting attribute | Pick the attribute giving the purest child nodes |
| Entropy and information gain | Measures of impurity and of impurity reduction |
| Searching for simple trees | Prefer small trees (Occam's razor); finding the smallest is NP-complete |
| Overfitting, noise and pruning | Large trees memorise noise; pruning simplifies them |

---

## 2. Detailed Theory

### 2.1 Representing Concepts as Decision Trees

**Definition:** *A decision tree is a tree-structured classifier in which each **internal node** tests an attribute, each **branch** corresponds to a value (or range) of that attribute, and each **leaf node** assigns a class label.*

**Structure**

| Part | Meaning |
|---|---|
| Root node | First (topmost) attribute test; contains the whole training set |
| Internal (decision) node | Tests one attribute |
| Branch | Outcome of the test (an attribute value) |
| Leaf (terminal) node | Final class label (classification) or value (regression) |
| Depth | Length of the longest root-to-leaf path |

**Classification:** start at the root, follow the branch matching the instance's attribute value at every node, and output the label of the leaf reached.

**Logical representation:** every root-to-leaf path is a **conjunction (AND)** of attribute tests; the whole tree is a **disjunction (OR)** of these paths — i.e., a **Disjunctive Normal Form (DNF)** expression. For the PlayTennis tree (Section 5):

$$(\text{Outlook}=\text{Sunny}\wedge\text{Humidity}=\text{Normal})\ \vee\ (\text{Outlook}=\text{Overcast})\ \vee\ (\text{Outlook}=\text{Rain}\wedge\text{Wind}=\text{Weak})\ \Rightarrow\ \text{Play}=\text{Yes}$$

So a tree can be converted into **IF–THEN rules**, one per leaf.

**Expressive power:** a tree can represent any Boolean function of discrete attributes (e.g., AND, OR, XOR), though some functions (like XOR or parity) need a large tree.

**Types of trees:** *Classification tree* (discrete target) and *Regression tree* (continuous target; leaf = mean of the targets).

**Problems suited to decision trees:** instances described by attribute–value pairs; discrete target values; disjunctive concepts; training data that may contain errors or missing values.

**Advantages:** easy to interpret and visualise, no feature scaling needed, handles mixed data types, fast prediction (O(depth)), automatic feature selection.
**Disadvantages:** prone to overfitting, unstable (small data change → very different tree), greedy (not globally optimal), biased toward attributes with many values, axis-parallel splits only.

---

### 2.2 Recursive Induction of Decision Trees

**Idea:** build the tree **top-down and greedily** using *divide and conquer*: choose the best attribute for the current node, split the data by its values, and repeat the same procedure recursively on each subset. This is the **ID3** (Iterative Dichotomiser 3, Quinlan 1986) algorithm; **C4.5** and **CART** are its successors.

**Algorithm (ID3) – steps**

1. Create a node for the current training set S.
2. **If all examples in S have the same class** → make the node a leaf with that class.
3. **If no attributes remain** → make a leaf labelled with the **majority class** of S.
4. Otherwise, choose the attribute A with the highest **information gain**.
5. Make A the decision attribute of the node; for each value v of A, create a branch and the subset $S_v$ (examples with A = v).
6. If $S_v$ is empty → leaf labelled with the majority class of S; else **recursively** build the subtree on $S_v$ with attribute A removed.

**Stopping criteria:** (i) node is pure, (ii) no attributes left, (iii) no examples left, (iv) optional: maximum depth, minimum samples or minimum gain reached.

**Properties**
- *Greedy, no backtracking:* once an attribute is chosen it is never reconsidered, so the final tree may not be optimal.
- *Hypothesis space:* the complete space of discrete-valued functions, so the target concept is always representable.
- *Inductive bias:* prefers **shorter trees** and trees that place **high-information-gain attributes close to the root**.

**Extensions in C4.5:** uses *gain ratio*, handles continuous attributes (by choosing thresholds), handles missing values, and includes pruning. **CART** uses the *Gini index* and builds *binary* trees.

---

### 2.3 Choosing the Best Splitting Attribute

At every node we must decide which attribute to test. A good attribute splits the data into subsets that are as **pure** (dominated by a single class) as possible. Common **splitting criteria:**

| Criterion | Idea | Used by |
|---|---|---|
| **Information Gain** | Reduction in entropy after the split (higher is better) | ID3 |
| **Gain Ratio** | Information gain divided by split information (penalises many-valued attributes) | C4.5 |
| **Gini Index** | Reduction in Gini impurity (higher gain / lower weighted impurity is better) | CART |

**Problem with information gain:** it is biased toward attributes with many distinct values (e.g., an "ID" or "Date" attribute splits data into single-example subsets and gets maximum gain, yet is useless for prediction). **Gain ratio** corrects this by dividing by $SplitInfo$, which is large for attributes with many values.

**Gini impurity:** probability that a randomly chosen example would be mis-classified if labelled randomly according to the class distribution in the node; 0 = pure.

**Continuous attributes:** sort the values, consider thresholds between adjacent values (e.g., Temperature ≤ 25), and choose the threshold with the best gain, which converts the attribute to a Boolean test.

---

### 2.4 Entropy and Information Gain

**Entropy – definition:** *Entropy is a measure of the impurity (uncertainty or randomness) of a set of examples.* For a set S with classes having proportions $p_1,\dots,p_c$:

$$Entropy(S)=-\sum_{i=1}^{c}p_i\log_2p_i$$

(with $0\log_2 0 = 0$.)

**Behaviour (two classes):**
- All examples in one class (pure): Entropy = **0**.
- Equal split 50 : 50 (most impure): Entropy = **1** (maximum for two classes; maximum for c classes is $\log_2 c$).
- Entropy is expressed in **bits**.

**Information Gain – definition:** *Information gain of an attribute A is the expected reduction in entropy of S caused by partitioning S according to A.*

$$Gain(S,A)=Entropy(S)-\sum_{v\in Values(A)}\frac{|S_v|}{|S|}\,Entropy(S_v)$$

- The sum is the **weighted average entropy** of the child nodes after the split.
- **Rule:** choose the attribute with the **maximum information gain** (equivalently, minimum weighted child entropy).
- Gain ≥ 0; Gain = 0 means the attribute tells nothing about the class.

**Gain ratio:**
$$SplitInfo(S,A)=-\sum_v\frac{|S_v|}{|S|}\log_2\frac{|S_v|}{|S|},\qquad GainRatio(S,A)=\frac{Gain(S,A)}{SplitInfo(S,A)}$$

---

### 2.5 Searching for Simple Trees and Computational Complexity

**Search view:** learning a decision tree is a **search through the space of possible trees**. ID3 performs a **greedy, hill-climbing search from simple to complex trees**, guided by information gain, with no backtracking.

**Size of the search space:** with n Boolean attributes there are $2^{2^n}$ different Boolean functions (n = 3 → 256; n = 6 → about $1.8\times10^{19}$), so exhaustive search is impossible.

**Occam's Razor:** *Prefer the simplest (smallest) hypothesis that is consistent with the training data.* Reasons: (1) there are far fewer small trees than large trees, so a small tree that fits the data is unlikely to be a coincidence; (2) simpler trees generalise better, are cheaper to evaluate and are easier to understand.

**Computational complexity**
- Finding the **smallest** decision tree consistent with the training data is **NP-complete** (Hyafil & Rivest, 1976). Hence practical algorithms use **heuristics** (greedy information gain) that give *good*, not necessarily optimal, trees.
- **Training cost:** at each tree level, every attribute is evaluated over all m samples → about O(m·n) per level; with depth d the total is roughly **O(m·n·d)** (d ≤ n for categorical attributes; for balanced trees d ≈ log m). Continuous attributes add a sorting cost of O(m log m) per attribute.
- **Prediction cost:** O(d) — one test per level.
- **Space:** proportional to the number of nodes.

**Methods to obtain simpler trees:** stopping rules (pre-pruning), pruning after growth (post-pruning), and limiting depth/leaf size.

---

### 2.6 Overfitting, Noisy Data and Pruning

**Overfitting – definition:** *A tree overfits the training data if there is another, simpler tree with higher training error but lower error on unseen data.* The fully grown tree reaches 100% training accuracy but performs poorly on test data.

**Causes:** (1) **noisy data** — wrong class labels or attribute values; (2) very **small or unrepresentative** training sets; (3) trees grown too deep, with leaves containing only a few examples; (4) irrelevant attributes.

**Noisy data:** data containing errors (*label noise*: wrong class; *attribute noise*: wrong feature value) or contradictory examples. A tree trying to fit noise adds extra branches that only memorise the noisy points, harming generalisation. (Example in Section 5.)

**Detecting overfitting:** compare training and validation error; as the tree grows, training error keeps falling but validation error eventually **rises** (see diagram 4.5).

**Pruning** reduces tree size by removing sections that have little predictive power.

| Type | Idea |
|---|---|
| **Pre-pruning (early stopping)** | Stop growing early: maximum depth, minimum samples per node/leaf, minimum information gain, or statistical test (χ²) of significance |
| **Post-pruning** | Grow the **full tree**, then cut back using a validation set or a complexity measure — generally more effective |

**Post-pruning methods**
1. **Reduced-Error Pruning:** use a separate **validation set**. For each internal node, tentatively replace the subtree by a leaf with the majority class; keep the replacement if validation accuracy does **not decrease**. Repeat until pruning hurts.
2. **Rule Post-Pruning (C4.5):** convert the tree to one rule per leaf, remove preconditions that do not reduce estimated accuracy, then sort the rules by accuracy.
3. **Cost-Complexity Pruning (CART):** minimise $Error(T)+\alpha\,|\text{leaves}(T)|$; larger α gives a smaller tree.

**Other ways to handle noise / missing values:** majority-class leaves, assigning the most common value (or a probability-weighted fraction) to a missing attribute, and ensembles (Unit 5).

---

## 3. Mathematical Formulas and Derivations

### 3.1 Key formulas

| Formula | Symbols | Purpose |
|---|---|---|
| $Entropy(S)=-\sum p_i\log_2p_i$ | $p_i$ = proportion of class i in S | Impurity of a node |
| $Gain(S,A)=Entropy(S)-\sum\frac{\lvert S_v\rvert}{\lvert S\rvert}Entropy(S_v)$ | $S_v$ = subset with A = v | Quality of a split (ID3) |
| $SplitInfo(S,A)=-\sum\frac{\lvert S_v\rvert}{\lvert S\rvert}\log_2\frac{\lvert S_v\rvert}{\lvert S\rvert}$ | | Penalty for many-valued attributes |
| $GainRatio=Gain/SplitInfo$ | | Split quality (C4.5) |
| $Gini(S)=1-\sum p_i^2$ | | Impurity (CART) |
| $Gini_{split}=\sum\frac{\lvert S_v\rvert}{\lvert S\rvert}Gini(S_v)$ | | Weighted impurity after split |
| $\log_2x=\ln x/\ln 2$ | | Calculator conversion |
| Number of Boolean functions $=2^{2^n}$ | n Boolean attributes | Size of search space |

**Calculator tip:** $\log_2(x)=\ln(x)/0.6931$. Useful values: $\log_2(1/2)=-1$, $\log_2(1/4)=-2$, $\log_2(1/3)=-1.585$, $\log_2(2/3)=-0.585$.

### 3.2 Derivation: binary entropy is maximum at p = 0.5

For two classes with probabilities p and 1 − p:

$$H(p)=-p\log_2p-(1-p)\log_2(1-p)$$

Differentiate (using $\frac{d}{dp}[p\log_2p]=\log_2p+\frac{1}{\ln2}$):

$$H'(p)=-\log_2p-\tfrac{1}{\ln2}+\log_2(1-p)+\tfrac{1}{\ln2}=\log_2\frac{1-p}{p}$$

Setting $H'(p)=0\Rightarrow\frac{1-p}{p}=1\Rightarrow p=0.5$. And $H(0.5)=-0.5(-1)-0.5(-1)=\mathbf{1}$, whereas $H(0)=H(1)=0$. So entropy rises from 0 (pure) to a **maximum of 1 bit** at an equal split. ∎

### 3.3 Why "maximise information gain" = "minimise weighted child entropy"

$Gain(S,A)=Entropy(S)-E_A$ where $E_A=\sum\frac{|S_v|}{|S|}Entropy(S_v)$. For a given node, $Entropy(S)$ is a **constant** for all candidate attributes, so the attribute with the maximum gain is the one with the **smallest** expected child entropy $E_A$ — i.e., the one that leaves the least uncertainty about the class. ∎

### 3.4 Why gain ratio is needed (example)

An attribute that takes a unique value for each of m examples gives m pure subsets: every $Entropy(S_v)=0$, so $Gain=Entropy(S)$ (the maximum possible), but $SplitInfo=\log_2m$ is large, so $GainRatio=Entropy(S)/\log_2m$ is small. Gain ratio therefore stops useless "ID-like" attributes from being chosen.

### 3.5 Impurity measures compared (two classes, p = proportion of class 1)

| p | Entropy | Gini |
|---|---|---|
| 0 or 1 | 0 | 0 |
| 0.25 | 0.811 | 0.375 |
| 0.5 | 1.000 | 0.500 |

Both are 0 for pure nodes and maximum for an equal split; Gini avoids logarithms, so it is slightly faster.

---

## 4. Diagrams and Visual Representations

### 4.1 General structure of a decision tree

```
                    [ Root: Attribute A ]            <- internal node (test)
                    /         |         \
              value a1     value a2     value a3     <- branches
                 /            |            \
        [ Attribute B ]   [ Leaf: Class X ]  [ Leaf: Class Y ]   <- leaves
          /        \
     b1 /            \ b2
 [Leaf: Class X]   [Leaf: Class Y]
```

### 4.2 Final decision tree for the PlayTennis data (Section 5)

```mermaid
flowchart TD
    O{Outlook} -->|Sunny| H{Humidity}
    O -->|Overcast| Y1([Yes])
    O -->|Rain| W{Wind}
    H -->|High| N1([No])
    H -->|Normal| Y2([Yes])
    W -->|Weak| Y3([Yes])
    W -->|Strong| N2([No])
```

Plain-text version (easy to redraw in an exam):

```
                 Outlook
          /         |         \
      Sunny      Overcast      Rain
        |           |           |
    Humidity       YES         Wind
     /     \                  /    \
  High   Normal            Weak   Strong
   |        |                |       |
   NO      YES              YES      NO
```

### 4.3 Entropy curve (two classes)

```
 Entropy
  1.0 |            . ' ' ' .
      |         .'           '.
  0.5 |      .'                 '.
      |    .'                     '.
  0.0 |__.'___________|_____________'.__ p (proportion of class 1)
      0             0.5             1
   (pure)      (max impurity)     (pure)
```

### 4.4 ID3 recursive induction flowchart

```mermaid
flowchart TD
    A[Start with node and example set S] --> B{All examples same class?}
    B -- Yes --> L1[Make leaf with that class]
    B -- No --> C{Attributes left?}
    C -- No --> L2[Make leaf with majority class]
    C -- Yes --> D[Choose attribute A with max information gain]
    D --> E[Create one branch per value v of A]
    E --> F{S_v empty?}
    F -- Yes --> L3[Leaf with majority class of S]
    F -- No --> G[Recursively build subtree on S_v without A]
```

### 4.5 Overfitting – error vs tree size

```
 Error
   |  \
   |   \  .  validation / test error
   |    \  . .  . . . . .  (rises again -> overfitting)
   |     '.'
   |       \
   |        \_____  training error (keeps falling)
   |              \____
   +------------------------------ Tree size (number of nodes)
              ^
        best tree size (stop / prune here)
```

### 4.6 Effect of pruning

```
   Before pruning                    After pruning
      [ Humidity ]                      [ Humidity ]
       /       \                         /       \
    High      Normal                  High      Normal
     |           |                     |           |
    NO      [ Temperature ]           NO          YES   <- subtree replaced
             /    |     \                                  by majority leaf
          Cool  Mild   Hot
           |      |      |
          YES    YES     NO   (Hot = noisy example)
```

---

## 5. Solved Examples

### Example 1 – Building a decision tree with ID3 (PlayTennis)

**Training data (14 examples):**

| Day | Outlook | Temperature | Humidity | Wind | PlayTennis |
|---|---|---|---|---|---|
| D1 | Sunny | Hot | High | Weak | No |
| D2 | Sunny | Hot | High | Strong | No |
| D3 | Overcast | Hot | High | Weak | Yes |
| D4 | Rain | Mild | High | Weak | Yes |
| D5 | Rain | Cool | Normal | Weak | Yes |
| D6 | Rain | Cool | Normal | Strong | No |
| D7 | Overcast | Cool | Normal | Strong | Yes |
| D8 | Sunny | Mild | High | Weak | No |
| D9 | Sunny | Cool | Normal | Weak | Yes |
| D10 | Rain | Mild | Normal | Weak | Yes |
| D11 | Sunny | Mild | Normal | Strong | Yes |
| D12 | Overcast | Mild | High | Strong | Yes |
| D13 | Overcast | Hot | Normal | Weak | Yes |
| D14 | Rain | Mild | High | Strong | No |

**Step 1 – Entropy of the whole set** (9 Yes, 5 No):

$$Entropy(S)=-\tfrac{9}{14}\log_2\tfrac{9}{14}-\tfrac{5}{14}\log_2\tfrac{5}{14}=0.4098+0.5305=\mathbf{0.940}$$

**Step 2 – Information gain of each attribute**

*Outlook:* Sunny (2 Yes, 3 No) → E = 0.971; Overcast (4 Yes, 0 No) → E = 0; Rain (3 Yes, 2 No) → E = 0.971.

$$Gain(S,Outlook)=0.940-\left[\tfrac{5}{14}(0.971)+\tfrac{4}{14}(0)+\tfrac{5}{14}(0.971)\right]=0.940-0.694=\mathbf{0.247}$$

*Humidity:* High (3 Yes, 4 No) → E = 0.985; Normal (6 Yes, 1 No) → E = 0.592.

$$Gain(S,Humidity)=0.940-\left[\tfrac{7}{14}(0.985)+\tfrac{7}{14}(0.592)\right]=0.940-0.788=\mathbf{0.152}$$

*Wind:* Weak (6 Yes, 2 No) → E = 0.811; Strong (3 Yes, 3 No) → E = 1.

$$Gain(S,Wind)=0.940-\left[\tfrac{8}{14}(0.811)+\tfrac{6}{14}(1)\right]=0.940-0.892=\mathbf{0.048}$$

*Temperature:* Hot (2 Yes, 2 No) → E = 1; Mild (4 Yes, 2 No) → E = 0.918; Cool (3 Yes, 1 No) → E = 0.811.

$$Gain(S,Temperature)=0.940-\left[\tfrac{4}{14}(1)+\tfrac{6}{14}(0.918)+\tfrac{4}{14}(0.811)\right]=0.940-0.911=\mathbf{0.029}$$

| Attribute | Outlook | Humidity | Wind | Temperature |
|---|---|---|---|---|
| Gain | **0.247** | 0.152 | 0.048 | 0.029 |

**Outlook has the highest gain → it becomes the root.**

**Step 3 – Expand each branch**

- **Overcast** (D3, D7, D12, D13): all Yes → **leaf = Yes**.
- **Sunny** (D1, D2, D8, D9, D11; 2 Yes, 3 No, E = 0.971): *Humidity* separates perfectly (High → D1, D2, D8 all No; Normal → D9, D11 both Yes), gain = 0.971, the best choice.
- **Rain** (D4, D5, D6, D10, D14; 3 Yes, 2 No): *Wind* separates perfectly (Weak → D4, D5, D10 all Yes; Strong → D6, D14 both No).

**Final tree:** see diagram 4.2. **Rules:**
1. IF Outlook = Overcast THEN Yes
2. IF Outlook = Sunny AND Humidity = Normal THEN Yes
3. IF Outlook = Sunny AND Humidity = High THEN No
4. IF Outlook = Rain AND Wind = Weak THEN Yes
5. IF Outlook = Rain AND Wind = Strong THEN No

**Prediction:** (Sunny, Cool, High, Strong) → Outlook = Sunny → Humidity = High → **No**.

### Example 2 – Gain ratio and Gini index (same data, attribute Outlook)

**Gain ratio:**
$SplitInfo=-\left[\tfrac{5}{14}\log_2\tfrac{5}{14}\times2+\tfrac{4}{14}\log_2\tfrac{4}{14}\right]=0.5305\times2+0.5164=1.577$
$GainRatio=0.247/1.577=\mathbf{0.157}$

**Gini index:**
- $Gini(S)=1-(9/14)^2-(5/14)^2=1-0.4133-0.1276=\mathbf{0.459}$
- Sunny: $1-(0.4)^2-(0.6)^2=0.48$; Overcast: 0; Rain: 0.48
- Weighted Gini $=\tfrac{5}{14}(0.48)+0+\tfrac{5}{14}(0.48)=0.343$
- Gini gain $=0.459-0.343=\mathbf{0.116}$

### Example 3 – Effect of noisy data and pruning

Add a **noisy** example D15: (Sunny, Hot, Normal, Strong) → **No** (mislabelled).

- The node *Sunny → Humidity = Normal* now holds D9 (Yes), D11 (Yes) and D15 (No) — **impure**.
- To fit the training data exactly, the tree must add another test, e.g., **Temperature** (Cool → Yes, Mild → Yes, Hot → No). This subtree only *memorises the noisy point*, so the tree **overfits** (see diagram 4.6).
- **Reduced-error pruning:** replace that Temperature subtree by a leaf with the majority class (**Yes**, 2 of 3). If validation accuracy does not decrease (it normally improves because the noise is ignored), keep the simpler tree.

### Example 4 – Entropy of simple distributions

| Node distribution | Calculation | Entropy |
|---|---|---|
| 7 Yes, 7 No | $-\frac12\log_2\frac12\times2$ | **1** |
| 14 Yes, 0 No | $-1\log_21$ | **0** |
| 3 Yes, 1 No | $-\frac34\log_2\frac34-\frac14\log_2\frac14=0.311+0.5$ | **0.811** |

---

## 6. Algorithms and Python Implementation

### 6.1 ID3 pseudocode

```
ID3(Examples, TargetAttribute, Attributes)
  Create a Root node
  If all Examples have the same class c        -> return Root labelled c
  If Attributes is empty                        -> return Root labelled majority class of Examples
  A  <- attribute in Attributes with highest Gain(Examples, A)
  Root.attribute <- A
  For each value v of A:
      Add a branch for A = v
      Sv <- subset of Examples with A = v
      If Sv is empty -> attach a leaf with majority class of Examples
      Else           -> attach subtree ID3(Sv, TargetAttribute, Attributes - {A})
  Return Root
```

**Dry run:** see Example 1 — root = Outlook (gain 0.247); Overcast branch becomes a leaf; Sunny branch splits on Humidity; Rain branch splits on Wind.

**Complexity:** training ≈ O(m·n·d); prediction O(d); finding the smallest tree is NP-complete (greedy ID3 is only a heuristic).

### 6.2 Python – entropy and information gain from scratch

```python
import numpy as np
from collections import Counter

def entropy(labels):
    counts = np.array(list(Counter(labels).values()))
    p = counts / counts.sum()
    return -np.sum(p * np.log2(p))

def info_gain(attr_values, labels):
    total = entropy(labels)
    weighted = 0
    for v in set(attr_values):
        subset = [l for a, l in zip(attr_values, labels) if a == v]
        weighted += len(subset) / len(labels) * entropy(subset)
    return total - weighted

labels  = ["No","No","Yes","Yes","Yes","No","Yes","No","Yes","Yes","Yes","Yes","Yes","No"]
outlook = ["Sunny","Sunny","Overcast","Rain","Rain","Rain","Overcast",
           "Sunny","Sunny","Rain","Sunny","Overcast","Overcast","Rain"]

print(entropy(labels))            # about 0.940
print(info_gain(outlook, labels)) # about 0.247
```

### 6.3 Python – scikit-learn tree with pruning controls

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)

# Unpruned tree (may overfit)
full = DecisionTreeClassifier(criterion="entropy", random_state=0).fit(X_tr, y_tr)

# Pre-pruning (max_depth, min_samples_leaf) + post-pruning (ccp_alpha)
pruned = DecisionTreeClassifier(criterion="entropy", max_depth=3,
                                min_samples_leaf=5, ccp_alpha=0.01,
                                random_state=0).fit(X_tr, y_tr)

print("Full   train/test:", full.score(X_tr, y_tr),   full.score(X_te, y_te))
print("Pruned train/test:", pruned.score(X_tr, y_tr), pruned.score(X_te, y_te))
print(export_text(pruned))
```

---

## 7. Comparison Tables

### 7.1 ID3 vs C4.5 vs CART

| Basis | ID3 | C4.5 | CART |
|---|---|---|---|
| Splitting criterion | Information gain | Gain ratio | Gini index (classification), variance (regression) |
| Attribute types | Categorical only | Categorical + continuous | Categorical + continuous |
| Missing values | Not handled | Handled | Handled (surrogate splits) |
| Tree shape | Multi-way | Multi-way | **Binary** |
| Pruning | None | Rule post-pruning | Cost-complexity pruning |
| Output | Classification | Classification | Classification and regression |

### 7.2 Entropy vs Gini Index

| Basis | Entropy | Gini |
|---|---|---|
| Formula | $-\sum p_i\log_2p_i$ | $1-\sum p_i^2$ |
| Range (2 classes) | 0 to 1 | 0 to 0.5 |
| Computation | Needs logarithm (slower) | No logarithm (faster) |
| Used in | ID3, C4.5 | CART |
| Results | Usually very similar trees | |

### 7.3 Information Gain vs Gain Ratio

| Basis | Information Gain | Gain Ratio |
|---|---|---|
| Formula | $Entropy(S)-\sum\frac{\lvert S_v\rvert}{\lvert S\rvert}Entropy(S_v)$ | Gain / SplitInfo |
| Bias | Favours many-valued attributes | Corrects this bias |
| Problem | May select ID-like attributes | May over-favour attributes with very small SplitInfo |

### 7.4 Pre-pruning vs Post-pruning

| Basis | Pre-pruning | Post-pruning |
|---|---|---|
| When | While building the tree | After the full tree is built |
| Method | Max depth, min samples, min gain | Reduced-error, rule post-pruning, cost-complexity |
| Cost | Cheaper and faster | More computation |
| Risk | May stop too early (underfit) | Better accuracy, needs more time/validation data |

### 7.5 Overfitting vs Underfitting (trees)

| Basis | Overfitting | Underfitting |
|---|---|---|
| Tree size | Too large/deep | Too small/shallow |
| Training error | Very low | High |
| Test error | High | High |
| Remedy | Pruning, limit depth, more data | Grow the tree further, add features |

---

## 8. Exam Questions and Answers

### 2-Mark Questions

**Q1. What is a decision tree?**
A tree-structured classifier in which internal nodes test attributes, branches represent attribute values and leaf nodes hold class labels.

**Q2. Define entropy.**
Entropy measures the impurity or uncertainty of a set of examples: $Entropy(S)=-\sum p_i\log_2p_i$. It is 0 for a pure set and 1 for a 50:50 two-class set.

**Q3. Define information gain.**
The expected reduction in entropy produced by splitting the set on an attribute: $Gain(S,A)=Entropy(S)-\sum\frac{|S_v|}{|S|}Entropy(S_v)$.

**Q4. Why is gain ratio used instead of information gain?**
Information gain is biased toward attributes with many values; gain ratio divides it by SplitInfo to penalise such attributes.

**Q5. What is overfitting in a decision tree?**
A tree fits the training data (including noise) too closely, giving very low training error but poor accuracy on unseen data.

**Q6. What is pruning?**
Removing branches or subtrees that give little predictive power in order to reduce tree size and overfitting.

**Q7. State Occam's razor.**
Prefer the simplest hypothesis (smallest tree) that is consistent with the training data.

**Q8. What is the stopping condition of ID3?**
All examples in a node belong to the same class, no attributes remain, or no examples remain.

**Q9. What is the Gini index?**
A measure of node impurity, $Gini=1-\sum p_i^2$, used by CART; 0 means a pure node.

**Q10. Is finding the smallest decision tree easy?**
No — finding the smallest tree consistent with the data is NP-complete, so greedy heuristics are used.

---

### 5-Mark Questions

**Q1. How is a concept represented using a decision tree? Explain with an example.**
*Answer:* Define the tree (root, internal node, branch, leaf) → classification procedure → show diagram 4.2 → write the DNF and IF–THEN rules for PlayTennis (Section 2.1/Example 1) → mention the types of problems suited to trees.

**Q2. Explain the ID3 algorithm with its steps and stopping conditions.**
*Answer:* Write the steps of Section 2.2 or the pseudocode (6.1) → flowchart 4.4 → mention greedy nature, no backtracking and inductive bias (short trees, high-gain attributes near the root).

**Q3. Explain entropy and information gain with formulas and an example.**
*Answer:* Definitions and formulas (2.4) → entropy curve 4.3 (0 for pure, 1 for 50:50) → worked example: Entropy(S) = 0.940 and Gain(Outlook) = 0.247 (Example 1).

**Q4. Explain the different attribute selection (splitting) measures.**
*Answer:* Information gain, gain ratio and Gini index with formulas and which algorithm uses each (Section 2.3, table 7.1/7.2), plus the bias of information gain toward many-valued attributes.

**Q5. What is overfitting? How can it be avoided in decision trees?**
*Answer:* Definition and causes (noise, small data, deep trees) → graph 4.5 → pre-pruning vs post-pruning (table 7.4) → reduced-error pruning, rule post-pruning, cost-complexity pruning.

**Q6. Discuss the computational complexity of decision tree learning and the role of Occam's razor.**
*Answer:* Search space $2^{2^n}$ → ID3 as greedy hill climbing → NP-completeness of the smallest tree → training O(m·n·d) and prediction O(d) → Occam's razor and its justification.

---

### 10-Mark Questions

**Q1. Explain the ID3 algorithm. Construct a decision tree for the following PlayTennis data using information gain (Section 5, Example 1 data).**

*Answer outline:*
1. **Algorithm** — steps, pseudocode and flowchart (2.2, 6.1, 4.4).
2. **Entropy of S** = 0.940 (9 Yes / 5 No).
3. **Gain of each attribute:** Outlook 0.247, Humidity 0.152, Wind 0.048, Temperature 0.029 — show the weighted-entropy calculation for each.
4. **Root = Outlook**; Overcast → Yes; expand Sunny with Humidity and Rain with Wind (both give pure subsets).
5. **Draw the final tree** (diagram 4.2) and write the rules.
6. **Classify a new example,** e.g. (Sunny, Cool, High, Strong) → No.

**Q2. Explain overfitting, noisy data and pruning in decision tree learning. Describe the various pruning techniques.**

*Answer outline:*
1. **Overfitting** — definition, causes, graph 4.5.
2. **Noisy data** — label/attribute noise; example D15 and how the tree grows a useless Temperature test (Example 3, diagram 4.6).
3. **Pre-pruning** — max depth, min samples, min gain, χ² test.
4. **Post-pruning** — reduced-error pruning (steps), rule post-pruning (C4.5), cost-complexity pruning (CART, $Error+\alpha|leaves|$).
5. **Table 7.4** and conclusion: post-pruning usually gives better accuracy.

**Q3. Explain entropy, information gain, gain ratio and Gini index. Why is search for the smallest decision tree computationally difficult? Explain Occam's razor.**

*Answer outline:*
1. Definitions and formulas (2.3, 2.4, 3.1) with the entropy curve (4.3) and the derivation that entropy is maximum (= 1) at p = 0.5 (3.2).
2. Numerical illustration: Gain ratio 0.157 and Gini gain 0.116 for Outlook (Example 2).
3. **Complexity:** $2^{2^n}$ possible functions; smallest-tree problem is NP-complete; ID3 uses greedy search; training O(m·n·d).
4. **Occam's razor** and the reasons for preferring small trees.

---

### Numerical Questions

**N1.** A node contains 6 positive and 2 negative examples. Find its entropy.

*Solution:* p₊ = 6/8 = 0.75, p₋ = 0.25. $E=-0.75\log_20.75-0.25\log_20.25=0.311+0.5=\mathbf{0.811}$.

**N2.** A set S has 10 examples (6 Yes, 4 No). Attribute A splits it into A₁ (4 examples: 4 Yes, 0 No) and A₂ (6 examples: 2 Yes, 4 No). Find Gain(S, A).

*Solution:*
- $Entropy(S)=-0.6\log_20.6-0.4\log_20.4=0.442+0.529=0.971$
- $Entropy(A_1)=0$; $Entropy(A_2)=-\frac13\log_2\frac13-\frac23\log_2\frac23=0.528+0.390=0.918$
- Weighted = $0.4(0)+0.6(0.918)=0.551$
- $Gain=0.971-0.551=\mathbf{0.420}$

**N3.** For the split in N2 find the gain ratio.

*Solution:* $SplitInfo=-0.4\log_20.4-0.6\log_20.6=0.529+0.442=0.971$; $GainRatio=0.420/0.971=\mathbf{0.433}$.

**N4.** For the split in N2 find the Gini gain.

*Solution:* $Gini(S)=1-0.6^2-0.4^2=0.48$. $Gini(A_1)=0$; $Gini(A_2)=1-(1/3)^2-(2/3)^2=0.444$. Weighted = $0.6(0.444)=0.267$. Gini gain $=0.48-0.267=\mathbf{0.213}$.

**N5.** How many different Boolean functions can be defined on 4 Boolean attributes? Why does this prevent exhaustive search?

*Solution:* $2^{2^4}=2^{16}=\mathbf{65{,}536}$ functions. The number grows doubly exponentially (n = 6 gives ≈ 1.8 × 10¹⁹), so greedy heuristics are required.

**N6.** Write the IF–THEN rules for the tree of diagram 4.2 that predict **No**.

*Solution:* (1) IF Outlook = Sunny AND Humidity = High THEN No. (2) IF Outlook = Rain AND Wind = Strong THEN No.

---

## 9. Unit Revision

### Important definitions

- **Decision tree:** tree of attribute tests with class labels at the leaves.
- **Entropy:** impurity of a set. **Information gain:** reduction in entropy after a split.
- **Gain ratio:** gain ÷ split information. **Gini index:** $1-\sum p_i^2$.
- **Occam's razor:** prefer the simplest consistent hypothesis.
- **Overfitting:** low training error but high test error. **Pruning:** removing subtrees to simplify the tree.

### Important formulas

- $Entropy(S)=-\sum p_i\log_2p_i$
- $Gain(S,A)=Entropy(S)-\sum\frac{|S_v|}{|S|}Entropy(S_v)$
- $SplitInfo=-\sum\frac{|S_v|}{|S|}\log_2\frac{|S_v|}{|S|}$; $GainRatio=Gain/SplitInfo$
- $Gini=1-\sum p_i^2$
- Number of Boolean functions $=2^{2^n}$

### Important diagrams

General decision-tree structure; PlayTennis tree; entropy curve; ID3 flowchart; overfitting curve; before/after pruning.

### Important algorithms

ID3 (greedy, top-down, recursive); reduced-error pruning; cost-complexity pruning.

### Quick revision points

- PlayTennis: Entropy(S) = 0.940; Gains: Outlook 0.247 > Humidity 0.152 > Wind 0.048 > Temperature 0.029 → **root = Outlook**.
- Pure node → entropy 0; 50:50 two-class node → entropy 1.
- ID3 is greedy (no backtracking) and prefers short trees.
- Smallest-tree search is NP-complete; training ≈ O(m·n·d), prediction O(d).
- Tree = disjunction (OR) of conjunctions (AND) of attribute tests.
- Post-pruning generally works better than pre-pruning; use a validation set.

### Common mistakes to avoid

- Using log base 10 or ln instead of **log base 2** in entropy.
- Forgetting the **weights** $|S_v|/|S|$ in the weighted entropy.
- Computing gain with the wrong total entropy (always use the entropy of the *current node's* subset when expanding branches).
- Re-using an attribute already chosen on the same path (ID3 removes it).
- Saying decision trees need feature scaling (they do not).
- Not mentioning a stopping condition or leaf labels when drawing the final tree.
- Confusing pre-pruning (stop early) with post-pruning (cut after full growth).

---

## 10. Final Syllabus Checklist

| # | Syllabus Topic | Covered |
|---|---|---|
| 1 | Representing Concepts as Decision Trees | ✅ (2.1) |
| 2 | Recursive Induction of Decision Trees | ✅ (2.2) |
| 3 | Choosing the Best Splitting Attribute | ✅ (2.3) |
| 4 | Entropy and Information Gain | ✅ (2.4) |
| 5 | Searching for Simple Trees and Computational Complexity | ✅ (2.5) |
| 6 | Overfitting, Noisy Data and Pruning | ✅ (2.6) |

**All topics of Unit 4 are covered.**
