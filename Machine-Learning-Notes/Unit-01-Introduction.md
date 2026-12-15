# Unit 1 – Introduction to Machine Learning

> **Syllabus:** Introduction to Artificial Intelligence · Machine Learning · Deep Learning · Types of Machine Learning · Applications of Machine Learning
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

Machine Learning (ML) is the branch of computer science in which computers **learn patterns from data** and improve their performance with experience, instead of being explicitly programmed with fixed rules. It powers spam filters, recommendation systems, voice assistants, medical diagnosis tools and self-driving cars.

**Why this unit matters:** It builds the vocabulary used in every later unit (regression, trees, neural networks, SVM, clustering, etc.). Questions such as *"Define ML and explain its types"* or *"Differentiate AI, ML and DL"* are very common in university papers.

**Overview of topics**

| Topic | One-line summary |
|---|---|
| Artificial Intelligence | Making machines behave intelligently |
| Machine Learning | A subset of AI that learns from data |
| Deep Learning | A subset of ML using many-layered neural networks |
| Types of ML | Supervised, Unsupervised, Semi-supervised, Reinforcement |
| Applications | Healthcare, finance, e-commerce, vision, language, etc. |

---

## 2. Detailed Theory

### 2.1 Introduction to Artificial Intelligence (AI)

**Definition:** *Artificial Intelligence is the branch of computer science that builds machines and software capable of performing tasks that normally require human intelligence, such as reasoning, learning, problem solving, perception and language understanding.*

The term was coined by **John McCarthy** in 1956 (Dartmouth Conference).

**Main goals of AI:** reasoning and problem solving, knowledge representation, learning, perception (vision, speech), natural language understanding, and planning/robotics.

**Types of AI (by capability)**

| Type | Meaning | Status |
|---|---|---|
| Narrow (Weak) AI | Performs one specific task well (chess, face recognition, Siri) | Exists today |
| General (Strong) AI | Human-level intelligence across all tasks | Research goal |
| Super AI | Intelligence exceeding humans | Hypothetical |

**Approaches to AI:** Rule-based/expert systems, search and planning, machine learning, and neural/deep learning.

**Advantages:** automates repetitive work, works 24×7, reduces human error, handles huge data.
**Disadvantages:** high cost, needs large data, lacks common sense/creativity, may be biased, can cause job displacement.

---

### 2.2 Machine Learning (ML)

**Definition (Arthur Samuel, 1959):** *Machine Learning is the field of study that gives computers the ability to learn without being explicitly programmed.*

**Formal definition (Tom Mitchell, 1997):** *A computer program is said to learn from experience **E** with respect to some class of tasks **T** and performance measure **P**, if its performance at tasks in T, as measured by P, improves with experience E.*

**Working principle**

Traditional programming takes *Data + Rules → Output*. ML reverses this: it takes *Data + Output (answers) → Rules (Model)*. The learned model is then used on new, unseen data.

**Basic terminology**

| Term | Meaning |
|---|---|
| Feature (attribute) | An input variable describing an example (e.g., age, salary) |
| Label / Target | The output to be predicted (e.g., "spam" / "not spam") |
| Training set | Data used to learn the model |
| Test set | Unseen data used to evaluate the model |
| Model | The learned function mapping inputs to outputs |
| Overfitting | Model memorises training data and performs poorly on new data |
| Underfitting | Model is too simple to capture the pattern |

**Steps in an ML project (workflow):** problem definition → data collection → data preprocessing (cleaning, normalisation) → feature selection → model selection → training → evaluation → tuning → deployment.

**Advantages:** learns automatically from data, handles complex/high-dimensional problems, improves with more data, adapts to change.
**Disadvantages:** needs large quality data, training can be expensive, results may be hard to interpret, risk of bias and overfitting.

---

### 2.3 Deep Learning (DL)

**Definition:** *Deep Learning is a subset of Machine Learning that uses artificial neural networks with many hidden layers (deep architectures) to automatically learn hierarchical representations of data.*

**Key ideas**

- Each layer learns a more abstract feature than the previous one. For images: pixels → edges → shapes → objects.
- **Automatic feature extraction:** unlike classical ML, features need not be hand-crafted.
- Learning is done using **backpropagation** and **gradient descent** (covered in Unit 6).

**Common architectures:** Feed-forward ANN, Convolutional Neural Network (CNN) for images, Recurrent Neural Network (RNN/LSTM) for sequences, Transformers for language.

**Why DL became popular:** (1) huge datasets, (2) powerful GPUs, (3) better algorithms and open frameworks (TensorFlow, PyTorch).

**Advantages:** very high accuracy on images, speech and text; no manual feature engineering.
**Disadvantages:** needs massive data and computing power, long training time, "black-box" nature.

**Relationship:** AI ⊃ ML ⊃ DL (see diagram in Section 4).

---

### 2.4 Types of Machine Learning

#### (a) Supervised Learning

**Definition:** *Learning from a **labelled** dataset in which every input example has a known correct output; the model learns the mapping from input X to output Y.*

- **Classification:** output is a discrete category (spam/not spam, disease/no disease). Algorithms: Logistic Regression, Decision Tree, SVM, KNN, Naive Bayes.
- **Regression:** output is a continuous value (house price, temperature). Algorithms: Linear Regression, Polynomial Regression, Regression Trees.

**Example:** Training on emails labelled *spam/not spam* to classify new emails.

#### (b) Unsupervised Learning

**Definition:** *Learning from **unlabelled** data to discover hidden structure or patterns without any correct answers given.*

- **Clustering:** grouping similar items (K-Means, Hierarchical).
- **Association rule mining:** finding relationships (market-basket: "bread → butter").
- **Dimensionality reduction:** reducing the number of features (PCA).

**Example:** Grouping customers into segments by purchase behaviour.

#### (c) Semi-supervised Learning

**Definition:** *Learning from a dataset that contains a **small amount of labelled data and a large amount of unlabelled data**.*

Useful when labelling is costly (medical images, speech). The labelled part guides learning; the unlabelled part improves the model's understanding of data structure. **Example:** Classifying web pages or photos with only a few labelled samples.

#### (d) Reinforcement Learning (RL)

**Definition:** *A learning paradigm in which an **agent** interacts with an **environment**, takes **actions**, and receives **rewards or penalties**, learning a policy that maximises the cumulative reward.*

| Component | Meaning |
|---|---|
| Agent | The learner / decision maker |
| Environment | The world the agent interacts with |
| State (s) | Current situation |
| Action (a) | Choice made by the agent |
| Reward (r) | Feedback signal |
| Policy (π) | Strategy mapping states to actions |

**Examples:** game playing (chess, Go), robot navigation, self-driving cars, traffic-light control.

---

### 2.5 Applications of Machine Learning

| Domain | Applications |
|---|---|
| Healthcare | Disease diagnosis, medical image analysis, drug discovery |
| Finance | Fraud detection, credit scoring, stock prediction |
| E-commerce / Media | Product and movie recommendations (Amazon, Netflix) |
| Computer Vision | Face recognition, object detection, self-driving cars |
| Natural Language Processing | Machine translation, chatbots, sentiment analysis, spam filtering |
| Speech | Voice assistants (Siri, Alexa), speech-to-text |
| Transportation | Route optimisation, traffic prediction, autonomous vehicles |
| Agriculture | Crop disease detection, yield prediction |
| Cyber Security | Intrusion and malware detection |
| Manufacturing | Predictive maintenance, quality inspection |

---

## 3. Mathematical Formulas and Derivations

This unit is conceptual; only the basic formulas needed for evaluation and RL are listed.

### 3.1 Supervised learning as function approximation

$$y = f(x) + \varepsilon$$

- *x* = input features, *y* = output/label, *f* = unknown true function, *ε* = noise.
- The model learns an approximation $\hat{f}$ so that $\hat{y} = \hat{f}(x)$ is close to $y$.

### 3.2 Loss function (Mean Squared Error, for regression)

$$MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

*Purpose:* measures average squared prediction error; training tries to **minimise** it.

### 3.3 Classification performance measures (from the confusion matrix)

|  | Predicted Positive | Predicted Negative |
|---|---|---|
| **Actual Positive** | TP | FN |
| **Actual Negative** | FP | TN |

$$Accuracy = \frac{TP+TN}{TP+TN+FP+FN}$$

$$Precision = \frac{TP}{TP+FP} \qquad Recall = \frac{TP}{TP+FN}$$

$$F1 = \frac{2 \times Precision \times Recall}{Precision + Recall}$$

*Purpose:* Precision = how many predicted positives are correct; Recall = how many actual positives were found; F1 = their harmonic mean (useful for imbalanced data).

### 3.4 Artificial neuron (basis of Deep Learning)

$$y = \phi\left(\sum_{i=1}^{n} w_i x_i + b\right)$$

- $x_i$ = inputs, $w_i$ = weights, $b$ = bias, $\phi$ = activation function, $y$ = output.

### 3.5 Reinforcement learning – discounted return

$$G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots = \sum_{k=0}^{\infty}\gamma^{k} r_{t+k+1}$$

- $\gamma$ ($0 \le \gamma \le 1$) = discount factor; a smaller $\gamma$ values immediate rewards more.

### 3.6 Mitchell's definition as a formula

*Learning occurs if* $P(T, E_{new}) > P(T, E_{old})$, i.e., performance P on task T improves as experience E increases.

---

## 4. Diagrams and Visual Representations

### 4.1 AI vs ML vs DL (nested sets)

```
+---------------------------------------------------+
|  ARTIFICIAL INTELLIGENCE (AI)                     |
|  (any technique that mimics human intelligence)   |
|                                                   |
|   +-------------------------------------------+   |
|   |  MACHINE LEARNING (ML)                    |   |
|   |  (learns patterns from data)              |   |
|   |                                           |   |
|   |   +-----------------------------------+   |   |
|   |   |  DEEP LEARNING (DL)               |   |   |
|   |   |  (multi-layer neural networks)    |   |   |
|   |   +-----------------------------------+   |   |
|   +-------------------------------------------+   |
+---------------------------------------------------+
```

### 4.2 Traditional programming vs Machine Learning

```
Traditional:   Data  ----\
                          >---[ Program ]---> Output
               Rules ----/

Machine Learning:  Data   ----\
                               >---[ Learning Algorithm ]---> Rules (Model)
                   Output ----/
```

### 4.3 Machine Learning workflow

```mermaid
flowchart LR
    A[Problem Definition] --> B[Data Collection]
    B --> C[Data Preprocessing]
    C --> D[Feature Selection]
    D --> E[Model Selection and Training]
    E --> F[Evaluation]
    F -->|Not satisfactory| E
    F -->|Satisfactory| G[Deployment]
```

### 4.4 Types of Machine Learning

```mermaid
flowchart TD
    ML[Machine Learning] --> S[Supervised]
    ML --> U[Unsupervised]
    ML --> SS[Semi-supervised]
    ML --> R[Reinforcement]
    S --> S1[Classification]
    S --> S2[Regression]
    U --> U1[Clustering]
    U --> U2[Association]
    U --> U3[Dimensionality Reduction]
```

### 4.5 Supervised learning process

```
 Labelled Training Data (X, Y)
            |
            v
   +------------------+
   | Learning Algorithm|
   +------------------+
            |
            v
        [ MODEL ] <------ New input X
            |
            v
     Predicted output Y
```

### 4.6 Reinforcement learning loop

```
            action (a)
   +-------------------------+
   |                         v
+-------+              +-------------+
| AGENT |              | ENVIRONMENT |
+-------+              +-------------+
   ^                         |
   +--- state (s), reward (r)+
```

### 4.7 Deep neural network (simple)

```
 Input Layer    Hidden Layer 1   Hidden Layer 2   Output Layer
    (x1) o--------> o -----------> o ------------> o (y1)
    (x2) o--------> o -----------> o ------------> o (y2)
    (x3) o--------> o -----------> o
   (every node connects to all nodes in the next layer)
```

---

## 5. Solved Examples

### Example 1 – Mitchell's definition applied (theoretical)

| Problem | Task T | Performance P | Experience E |
|---|---|---|---|
| Spam filter | Classify emails as spam / not spam | % of emails correctly classified | Emails labelled by users |
| Checkers game | Playing checkers | % of games won against opponents | Games played against itself |
| Handwriting recognition | Recognising handwritten words from images | % of words correctly classified | Database of labelled handwritten words |

### Example 2 – Classification metrics (numerical)

**Problem:** A model tests 100 patients. Results: TP = 40, FP = 10, FN = 5, TN = 45. Find accuracy, precision, recall and F1-score.

**Solution:**

- Accuracy = (TP + TN) / Total = (40 + 45) / 100 = **0.85 (85%)**
- Precision = TP / (TP + FP) = 40 / 50 = **0.80**
- Recall = TP / (TP + FN) = 40 / 45 = **0.889**
- F1 = 2 × 0.80 × 0.889 / (0.80 + 0.889) = 1.422 / 1.689 = **0.842**

**Interpretation:** 85% of all predictions are correct; 80% of predicted positives are truly positive; the model finds 88.9% of the actual positive cases.

### Example 3 – Mean Squared Error (numerical)

**Problem:** Actual values y = [3, 5, 7]; predicted ŷ = [2, 5, 9]. Find MSE.

**Solution:** Errors = (3−2), (5−5), (7−9) = 1, 0, −2. Squares = 1, 0, 4. MSE = (1 + 0 + 4)/3 = **1.667**.

### Example 4 – Discounted return in RL (numerical)

**Problem:** An agent receives rewards r₁ = 1, r₂ = 0, r₃ = 2 with γ = 0.9. Find the return G.

**Solution:** G = 1 + 0.9(0) + 0.9²(2) = 1 + 0 + 0.81 × 2 = **2.62**.

---

## 6. Algorithms and Python Implementation

Unit 1 introduces concepts rather than specific algorithms, so only the general ML procedure and one small illustration are given.

### 6.1 General supervised-learning procedure (pseudocode)

```
1. Collect dataset D = {(x1,y1), (x2,y2), ..., (xn,yn)}
2. Preprocess data (clean, normalise, encode)
3. Split D into Training set and Test set
4. Choose a model and a loss function
5. Train: adjust model parameters to minimise loss on training set
6. Evaluate on Test set using a performance measure
7. If performance is poor -> tune / change model / get more data
8. Deploy the model for new inputs
```

### 6.2 Simple dry run – 1-Nearest-Neighbour classifier

**Training data:** (1,1) → A, (2,1) → A, (6,5) → B, (7,7) → B. **Query:** (2,2).

| Training point | Class | Euclidean distance to (2,2) |
|---|---|---|
| (1,1) | A | √2 = 1.41 |
| (2,1) | A | 1.00 |
| (6,5) | B | 5.00 |
| (7,7) | B | 7.07 |

The nearest point is (2,1) → the query is classified as **A**.

### 6.3 Python illustration (supervised classification)

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

X, y = load_iris(return_X_y=True)                       # labelled data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)               # train/test split

model = DecisionTreeClassifier()                        # choose model
model.fit(X_train, y_train)                             # training
y_pred = model.predict(X_test)                          # prediction
print("Accuracy:", accuracy_score(y_test, y_pred))      # evaluation
```

**Complexity note:** 1-NN prediction takes O(n·d) time per query (n = training samples, d = features) and O(n·d) space.

---

## 7. Comparison Tables

### 7.1 AI vs ML vs DL

| Basis | AI | ML | DL |
|---|---|---|---|
| Scope | Broadest field | Subset of AI | Subset of ML |
| Goal | Make machines intelligent | Learn from data | Learn deep representations |
| Data needed | Varies | Moderate | Very large |
| Feature extraction | Rules / manual | Mostly manual | Automatic |
| Hardware | Normal | Normal to moderate | GPUs / high power |
| Examples | Expert systems, robots | Spam filter, regression | Face recognition, ChatGPT-type models |

### 7.2 Supervised vs Unsupervised vs Semi-supervised vs Reinforcement

| Basis | Supervised | Unsupervised | Semi-supervised | Reinforcement |
|---|---|---|---|---|
| Data | Fully labelled | Unlabelled | Few labelled + many unlabelled | No dataset; interaction with environment |
| Feedback | Correct answers | None | Partial | Reward / penalty |
| Goal | Predict output | Find structure | Better prediction using both | Maximise cumulative reward |
| Tasks | Classification, regression | Clustering, association | Classification with scarce labels | Control, games |
| Example | Spam detection | Customer segmentation | Photo tagging | Game-playing agent |

### 7.3 Classification vs Regression

| Basis | Classification | Regression |
|---|---|---|
| Output | Discrete class label | Continuous value |
| Example | Spam / not spam | House price |
| Metrics | Accuracy, precision, recall, F1 | MSE, RMSE, R² |
| Algorithms | Logistic Regression, SVM | Linear Regression |

### 7.4 Traditional Programming vs Machine Learning

| Basis | Traditional programming | Machine learning |
|---|---|---|
| Input | Data + rules | Data + answers |
| Output | Answers | Rules (model) |
| Adaptation | Manual changes | Learns automatically from new data |
| Best for | Well-defined problems | Complex pattern-based problems |

---

## 8. Exam Questions and Answers

### 2-Mark Questions

**Q1. Define Machine Learning.**
Machine Learning is the field of study that gives computers the ability to learn from data and improve their performance with experience without being explicitly programmed (Arthur Samuel). Formally (Mitchell): a program learns from experience E for task T if its performance P on T improves with E.

**Q2. What is Artificial Intelligence?**
AI is the branch of computer science that creates machines capable of performing tasks requiring human intelligence, such as reasoning, learning, perception and decision making.

**Q3. What is Deep Learning?**
Deep Learning is a subset of ML that uses neural networks with many hidden layers to automatically learn hierarchical features from large amounts of data.

**Q4. Differentiate classification and regression.**
Classification predicts a discrete class label (e.g., spam / not spam), whereas regression predicts a continuous numerical value (e.g., price).

**Q5. What is reinforcement learning?**
It is learning in which an agent interacts with an environment, receives rewards or penalties for its actions, and learns a policy that maximises the total reward.

**Q6. What is semi-supervised learning?**
Learning from a dataset that has a small labelled portion and a large unlabelled portion.

**Q7. Define overfitting.**
Overfitting occurs when a model learns the training data (including noise) too well and performs poorly on unseen data.

---

### 5-Mark Questions

**Q1. Differentiate between AI, ML and DL.**
*Answer:* Draw the nested diagram (Section 4.1) and write: AI is the broad science of intelligent machines; ML is the subset of AI in which machines learn from data; DL is the subset of ML that uses deep neural networks. Then give 4–5 rows of Table 7.1 (scope, data requirement, feature extraction, hardware, examples).

**Q2. Explain supervised and unsupervised learning with examples.**
*Answer:*
- **Supervised:** labelled data (X, Y); model learns the mapping; types are classification (spam detection) and regression (price prediction). Algorithms: Decision Tree, SVM, Linear Regression.
- **Unsupervised:** unlabelled data; model finds hidden structure; types are clustering (customer segmentation), association (market-basket) and dimensionality reduction (PCA). Algorithms: K-Means, Hierarchical clustering.
- Add the comparison from Table 7.2 (data, feedback, goal, examples).

**Q3. Explain the steps/workflow of a machine learning project.**
*Answer:* Draw the flowchart in Section 4.3 and explain each stage in one line: problem definition, data collection, preprocessing, feature selection, model training, evaluation (with tuning loop), deployment.

**Q4. Discuss any five applications of Machine Learning.**
*Answer:* Healthcare (disease diagnosis), finance (fraud detection), e-commerce (recommendations), computer vision (face recognition), NLP (translation, chatbots). Give one line of explanation for each (see Section 2.5).

---

### 10-Mark Questions

**Q1. Define Machine Learning. Explain the different types of Machine Learning with suitable examples and diagrams.**

*Answer outline (write in this order):*

1. **Definition:** Samuel's and Mitchell's definitions (Section 2.2), with a T-P-E example such as a spam filter.
2. **Types** – for each, give definition, working, sub-types, algorithms, example:
   - *Supervised* (classification, regression) – labelled data; diagram 4.5.
   - *Unsupervised* (clustering, association, dimensionality reduction) – unlabelled data.
   - *Semi-supervised* – few labels + many unlabelled samples.
   - *Reinforcement* – agent, environment, reward; diagram 4.6.
3. **Diagram:** the tree in Section 4.4.
4. **Table:** the comparison in Section 7.2.
5. **Conclusion:** the choice of type depends on the data available and the problem.

**Q2. Explain Artificial Intelligence, Machine Learning and Deep Learning. How are they related? Give advantages, disadvantages and applications of each.**

*Answer outline:*

1. Define AI (with types: narrow, general, super), ML (with Mitchell's definition) and DL (with neuron/hidden-layer idea).
2. **Relationship:** AI ⊃ ML ⊃ DL; draw the diagram in Section 4.1.
3. **Comparison table:** Table 7.1.
4. **Advantages / disadvantages:** as listed in Sections 2.1–2.3 (any 3 each).
5. **Applications:** AI – expert systems, robotics; ML – spam filter, recommendations; DL – image and speech recognition.

**Q3. Describe the applications of Machine Learning in various domains, and explain the workflow used to build an ML application.**

*Answer outline:* Table of applications from Section 2.5 (at least 6 domains with a specific use each), followed by the workflow flowchart (Section 4.3) with a one-line explanation per stage, and a short example (e.g., building a spam classifier: collect labelled emails → clean text → extract word features → train a classifier → test accuracy → deploy).

---

### Numerical Questions

**N1.** A classifier gives TP = 50, FP = 10, FN = 20, TN = 120. Calculate accuracy, precision, recall and F1-score.

*Solution:* Total = 200.
- Accuracy = (50 + 120)/200 = **0.85**
- Precision = 50/(50 + 10) = 50/60 = **0.833**
- Recall = 50/(50 + 20) = 50/70 = **0.714**
- F1 = 2 × 0.833 × 0.714 / (0.833 + 0.714) = 1.190/1.547 = **0.769**

**N2.** Actual values are y = [10, 12, 14, 16] and predicted values are ŷ = [11, 12, 13, 18]. Find the MSE.

*Solution:* Errors = −1, 0, 1, −2. Squares = 1, 0, 1, 4. MSE = 6/4 = **1.5**.

**N3.** An RL agent receives rewards 2, 3, 4 at successive steps with γ = 0.5. Find the discounted return.

*Solution:* G = 2 + 0.5(3) + 0.5²(4) = 2 + 1.5 + 1 = **4.5**.

---

## 9. Unit Revision

### Important definitions

- **AI:** machines performing tasks that need human intelligence.
- **ML:** computers learning from data without explicit programming; Mitchell: P on T improves with E.
- **DL:** ML using multi-layer neural networks for automatic feature learning.
- **Supervised:** labelled data → predict output. **Unsupervised:** unlabelled data → find patterns. **Semi-supervised:** few labels + many unlabelled. **Reinforcement:** agent learns via reward and penalty.

### Important formulas

- Accuracy = (TP + TN)/(TP + TN + FP + FN)
- Precision = TP/(TP + FP); Recall = TP/(TP + FN)
- F1 = 2PR/(P + R)
- MSE = (1/n) Σ(y − ŷ)²
- Neuron: y = φ(Σ wᵢxᵢ + b)
- RL return: G = Σ γᵏ r(t+k+1)

### Important diagrams

AI ⊃ ML ⊃ DL; ML workflow; types-of-ML tree; supervised learning process; RL agent–environment loop; deep neural network.

### Important algorithms / procedures

General supervised-learning procedure; 1-NN dry run.

### Quick revision points

- ML = Data + Answers → Rules; traditional programming = Data + Rules → Answers.
- Classification → discrete output; regression → continuous output.
- Clustering and association are *unsupervised*; classification and regression are *supervised*.
- DL needs more data and compute but removes manual feature engineering.
- Always split data into training and test sets.

### Common mistakes to avoid

- Writing that DL and ML are separate from AI; DL is a *subset* of ML, which is a *subset* of AI.
- Confusing precision (correct among predicted positives) with recall (found among actual positives).
- Calling clustering "supervised".
- Forgetting examples and diagrams in 5- and 10-mark answers.
- Writing only the definition of ML without Mitchell's T-P-E form.

---

## 10. Final Syllabus Checklist

| # | Syllabus Topic | Covered |
|---|---|---|
| 1 | Introduction to Artificial Intelligence | ✅ (2.1) |
| 2 | Machine Learning | ✅ (2.2) |
| 3 | Deep Learning | ✅ (2.3) |
| 4 | Types of Machine Learning | ✅ (2.4) |
| 4a | Supervised Learning (classification, regression) | ✅ |
| 4b | Unsupervised Learning (clustering, association, dimensionality reduction) | ✅ |
| 4c | Semi-supervised Learning | ✅ |
| 4d | Reinforcement Learning | ✅ |
| 5 | Applications of Machine Learning | ✅ (2.5) |

**All topics of Unit 1 are covered.**
