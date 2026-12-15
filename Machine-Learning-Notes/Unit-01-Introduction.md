# Unit 1 – Introduction to Machine Learning

> **Syllabus:** Introduction to AI, ML and DL · Types of Machine Learning · Applications of Machine Learning
> **Filename:** `Unit-01-Introduction.md`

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

### Why this unit matters
Unit 1 is the foundation of the whole subject. Every later unit (regression, trees, SVM, neural networks, clustering, PCA) is a specific technique that belongs to one of the families introduced here. Exams often ask definitions, differences (AI vs ML vs DL, supervised vs unsupervised) and applications from this unit.

### Overview of topics

| Topic | One-line idea |
|---|---|
| **Artificial Intelligence (AI)** | Making machines behave intelligently. |
| **Machine Learning (ML)** | Machines learn patterns from data instead of being explicitly programmed. |
| **Deep Learning (DL)** | ML using neural networks with many layers. |
| **Types of ML** | Supervised, Unsupervised, Semi-supervised, Reinforcement. |
| **Applications** | Healthcare, finance, e-commerce, NLP, vision, transport, security, etc. |

---

## 2. Detailed Theory

## 2.1 Artificial Intelligence (AI)

**Definition (exam-ready):** **Artificial Intelligence** is the branch of computer science that aims to create machines or software capable of performing tasks that normally require human intelligence, such as reasoning, learning, perception, problem solving and language understanding.

**Simple explanation:** If a machine can *think, decide or act* in a way that looks intelligent to us, it is using AI.

**Detailed discussion**
- The term "Artificial Intelligence" was coined by **John McCarthy** (Dartmouth Conference, **1956**).
- **Alan Turing** (1950) proposed the **Turing Test**: if a human judge cannot tell whether answers come from a human or a machine, the machine is said to be intelligent.
- AI includes both **learning-based** methods (ML) and **non-learning** methods (rules, logic, search).

**Approaches to AI**
1. **Symbolic / rule-based AI:** knowledge written as IF–THEN rules (expert systems).
2. **Search and planning:** A\*, minimax (chess, route finding).
3. **Machine learning:** the system learns from data.
4. **Evolutionary methods:** genetic algorithms.

**Types of AI by capability**

| Type | Meaning | Example |
|---|---|---|
| **Narrow AI (Weak AI)** | Does one specific task | Face unlock, Siri, spam filter |
| **General AI (Strong AI)** | Human-level intelligence in any task | Does not exist yet |
| **Super AI** | Surpasses human intelligence | Hypothetical |

**Types of AI by functionality:** Reactive machines (Deep Blue) → Limited memory (self-driving cars) → Theory of mind (research stage) → Self-aware (hypothetical).

**Advantages:** automation, speed, 24×7 operation, handles dangerous tasks.
**Disadvantages:** high cost, lack of common sense and creativity, job displacement, bias and ethical concerns.
**Real-world examples:** chess engines, virtual assistants, expert systems for diagnosis, robots.
**Keywords:** *Turing test, narrow AI, general AI, expert system, intelligent agent, symbolic AI.*

---

## 2.2 Machine Learning (ML)

**Definition (Arthur Samuel, 1959):** Machine Learning is the field of study that gives computers the ability to learn **without being explicitly programmed**.

**Formal definition (Tom Mitchell, 1997):** *A computer program is said to **learn** from experience **E** with respect to some class of tasks **T** and performance measure **P**, if its performance at tasks in T, as measured by P, improves with experience E.*

**Simple explanation:** In normal programming we give *rules + data* and get *answers*. In ML we give *data + answers* and the computer finds the *rules*.

```
Traditional Programming :   Data  + Rules   ───►  Answers
Machine Learning        :   Data  + Answers ───►  Rules (Model)
```

**Working principle (mechanism)**
1. Collect data (examples).
2. Choose a model (a function with adjustable parameters).
3. Define a **loss/cost function** that measures error.
4. **Train**: adjust parameters to reduce the loss.
5. **Evaluate** on unseen (test) data.
6. **Deploy** and predict on new data.

**Important terms**

| Term | Meaning |
|---|---|
| **Feature (attribute)** | An input variable (e.g., area of house) |
| **Label (target)** | The output to predict (e.g., price) |
| **Training set** | Data used to learn the model |
| **Test set** | Unseen data used to measure performance |
| **Model / Hypothesis** | The learned function $f$ |
| **Overfitting** | Model memorises training data, performs poorly on new data |
| **Underfitting** | Model is too simple to capture the pattern |

**Characteristics**
- Improves with more data and experience.
- Finds patterns that are hard to code by hand.
- Predictions are probabilistic, not guaranteed.
- Needs good-quality data.

**Advantages:** automates decisions, adapts to new data, handles large and complex data, discovers hidden patterns.
**Disadvantages:** needs large quality data, risk of bias, overfitting, results sometimes hard to interpret, computation cost.

**Real-world examples:** spam filtering, movie recommendations, credit scoring, predicting house prices.
**Keywords:** *learning from data, T-P-E, training, testing, generalisation, model, feature, label.*

---

## 2.3 Deep Learning (DL)

**Definition (exam-ready):** **Deep Learning** is a subset of Machine Learning that uses **artificial neural networks with many hidden layers** (deep architectures) to automatically learn hierarchical representations of data.

**Simple explanation:** Each layer learns something a little more complex than the previous one. For an image: pixels → edges → shapes → eyes/nose → a face.

**Working principle**
1. Input layer receives raw data (pixels, audio, text).
2. Hidden layers compute weighted sums and apply **non-linear activation functions**.
3. Output layer gives the prediction.
4. **Backpropagation** with **gradient descent** adjusts weights to minimise the loss.

**Common architectures**

| Architecture | Best for |
|---|---|
| **ANN / MLP** | Tabular data |
| **CNN** (Convolutional NN) | Images, video |
| **RNN / LSTM / GRU** | Sequences, time series, text |
| **Transformer** | Language models, translation |
| **GAN, Autoencoder** | Image generation, compression |

**Characteristics**
- **Automatic feature extraction** (no manual feature engineering).
- Needs **large data** and **GPU/TPU** computing power.
- Accuracy typically keeps improving with more data.
- Often behaves as a **black box**.

**Advantages:** very high accuracy on images, speech and text; learns features automatically.
**Disadvantages:** huge data and computation, long training time, low interpretability, overfitting risk.
**Real-world examples:** face recognition, Google Translate, voice assistants, self-driving perception, chatbots.
**Keywords:** *neural network, hidden layers, activation function, backpropagation, feature learning, CNN, RNN, GPU.*

**Relationship:** $\text{DL} \subset \text{ML} \subset \text{AI}$.

---

## 2.4 Types of Machine Learning

ML algorithms are grouped by **the kind of feedback/data** available during learning.

### 2.4.1 Supervised Learning

**Definition:** Learning from a **labelled** dataset $\{(x_i, y_i)\}$, where each input $x_i$ has a known correct output $y_i$. The goal is to learn a mapping $f: X \rightarrow Y$ that predicts $y$ for new inputs.

**Simple explanation:** Learning with a teacher who gives the right answers.

**Two sub-types**

| Sub-type | Output | Examples |
|---|---|---|
| **Classification** | Discrete class/category | Spam / Not spam; disease / no disease |
| **Regression** | Continuous number | House price, temperature |

**Common algorithms:** Linear/Logistic Regression, Decision Tree, k-NN, Naive Bayes, SVM, Random Forest, Neural Networks.

**Working:** Training data → learning algorithm → model → predict on new data → compare with true labels → measure error.

**Advantages:** accurate and well understood; performance easy to measure.
**Disadvantages:** labelled data is costly and slow to create; may not generalise beyond training distribution.
**Examples:** email spam detection, house price prediction, handwritten digit recognition.
**Keywords:** *labelled data, target variable, classification, regression, training error, generalisation.*

### 2.4.2 Unsupervised Learning

**Definition:** Learning from **unlabelled** data $\{x_i\}$ to discover **hidden structure or patterns** without any target output.

**Simple explanation:** No teacher. The machine groups or summarises data by itself.

**Main tasks**
- **Clustering** – group similar items (K-Means, Hierarchical).
- **Association rule mining** – find items that occur together (Apriori; "bread → butter").
- **Dimensionality reduction** – compress features (PCA).
- **Anomaly detection** – find unusual data points.

**Advantages:** needs no labels; can reveal unknown patterns.
**Disadvantages:** hard to evaluate; results can be ambiguous; number of clusters often unknown.
**Examples:** customer segmentation, market basket analysis, news grouping.
**Keywords:** *unlabelled data, clustering, association, dimensionality reduction, pattern discovery.*

### 2.4.3 Semi-supervised Learning

**Definition:** Learning from a dataset that contains a **small amount of labelled data and a large amount of unlabelled data**.

**Simple explanation:** The teacher labels only a few examples. The machine uses those plus the structure of unlabelled data to learn.

**Common techniques:** self-training (pseudo-labelling), co-training, label propagation, EM-based methods.

**Advantages:** cheaper than fully supervised; often better than using the few labels alone.
**Disadvantages:** wrong pseudo-labels can reinforce errors; assumes labelled and unlabelled data come from the same distribution.
**Examples:** classifying web pages or medical images when only a few are labelled; Google Photos grouping faces then asking you to label one.
**Keywords:** *few labels, pseudo-label, self-training, cost reduction.*

### 2.4.4 Reinforcement Learning (RL)

**Definition:** Learning in which an **agent** interacts with an **environment**, takes **actions**, receives **rewards or penalties**, and learns a **policy** that maximises the **cumulative reward**.

**Simple explanation:** Learning by trial and error, like training a dog with treats.

**Key components**

| Component | Meaning |
|---|---|
| **Agent** | The learner/decision maker |
| **Environment** | The world the agent interacts with |
| **State ($s$)** | Current situation |
| **Action ($a$)** | Choice made by the agent |
| **Reward ($r$)** | Feedback signal (+ve or −ve) |
| **Policy ($\pi$)** | Strategy mapping states to actions |
| **Value function** | Expected future reward from a state |

**Characteristics:** feedback is **delayed**; agent must balance **exploration** (try new) and **exploitation** (use best known).
**Algorithms:** Q-Learning, SARSA, Deep Q-Network (DQN), Policy Gradient.
**Advantages:** learns in complex sequential decision problems with no labelled data.
**Disadvantages:** needs many trials; reward design is difficult; unsafe exploration in real world.
**Examples:** AlphaGo, robot walking, self-driving, game-playing agents, dynamic pricing.
**Keywords:** *agent, environment, reward, policy, exploration vs exploitation, Q-learning, Markov decision process.*

*(Extra, not in syllabus but useful: **Self-supervised learning** creates labels from the data itself, e.g., predicting the next word in a sentence.)*

---

## 2.5 Applications of Machine Learning

**Definition:** Applications of ML are real-world systems where a model trained on data automates prediction, classification, recommendation or decision making.

| Domain | Applications | ML type usually used |
|---|---|---|
| **Healthcare** | Disease diagnosis from X-ray/MRI, drug discovery, patient risk prediction | Supervised, DL |
| **Finance & Banking** | Credit scoring, fraud detection, algorithmic trading, loan default prediction | Supervised, Unsupervised (anomaly), RL |
| **E-commerce & Media** | Product/movie recommendations (Amazon, Netflix), dynamic pricing, customer segmentation | Unsupervised, Supervised |
| **Natural Language Processing** | Machine translation, chatbots, sentiment analysis, speech recognition | Supervised, DL |
| **Computer Vision** | Face recognition, object detection, OCR, medical imaging | DL (CNN) |
| **Transportation** | Self-driving cars, traffic prediction, route optimisation | DL, RL |
| **Cyber Security** | Spam/phishing detection, malware and intrusion detection | Supervised, Anomaly detection |
| **Agriculture** | Crop disease detection, yield prediction, soil analysis | Supervised, DL |
| **Education** | Personalised learning, student performance prediction | Supervised, Clustering |
| **Manufacturing** | Predictive maintenance, quality inspection | Supervised, Anomaly detection |
| **Marketing** | Customer churn prediction, targeted ads | Supervised, Clustering |
| **Gaming & Robotics** | Game-playing agents, robot control | RL |

**Typical ML project workflow:** problem definition → data collection → data cleaning/preprocessing → feature engineering → model selection → training → evaluation → deployment → monitoring.

**Advantages of ML applications:** automation, personalisation, better decisions, scalability.
**Challenges:** data privacy, bias and fairness, explainability, data quality, security of models.
**Keywords:** *recommendation system, fraud detection, sentiment analysis, predictive maintenance, computer vision, NLP, churn prediction.*

---

## 3. Mathematical Formulas and Derivations

### 3.1 Tom Mitchell's formal learning definition

Learning occurs when $P(T \mid E_2) > P(T \mid E_1)$ for experience $E_2$ larger than $E_1$.
- $T$ = task, $P$ = performance measure, $E$ = experience (training data).
- **Used:** to state formally what "learning" means (frequent 2-mark question).

### 3.2 Hypothesis (model) and loss

$$\hat{y} = f(x;\theta)$$

- $x$ = input features, $\theta$ = parameters learned, $\hat{y}$ = predicted output.

**Mean Squared Error (regression loss)**

$$MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

- $y_i$ = true value, $\hat{y}_i$ = predicted value, $n$ = number of samples.
- **Used:** to measure error in regression models.

**Binary Cross-Entropy (classification loss)**

$$L = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i\log\hat{p}_i + (1-y_i)\log(1-\hat{p}_i)\right]$$

- $\hat{p}_i$ = predicted probability of class 1.

### 3.3 Classification metrics (from the confusion matrix)

|  | Predicted Positive | Predicted Negative |
|---|---|---|
| **Actual Positive** | TP | FN |
| **Actual Negative** | FP | TN |

$$Accuracy=\frac{TP+TN}{TP+TN+FP+FN}\qquad Precision=\frac{TP}{TP+FP}\qquad Recall=\frac{TP}{TP+FN}$$

$$F1=\frac{2\cdot Precision\cdot Recall}{Precision+Recall}=\frac{2TP}{2TP+FP+FN}$$

- **Precision:** of all predicted positives, how many are truly positive.
- **Recall (sensitivity):** of all actual positives, how many were found.
- **F1:** harmonic mean of precision and recall.
- **Used:** evaluating classifiers, especially on imbalanced data.

**Derivation: F1 in terms of TP, FP, FN**

$$F1=\frac{2PR}{P+R},\quad P=\frac{TP}{TP+FP},\ R=\frac{TP}{TP+FN}$$

$$F1=\frac{2\cdot\frac{TP^2}{(TP+FP)(TP+FN)}}{\frac{TP(TP+FN)+TP(TP+FP)}{(TP+FP)(TP+FN)}}=\frac{2TP^2}{TP(2TP+FP+FN)}=\frac{2TP}{2TP+FP+FN}$$

### 3.4 Artificial neuron (basis of DL)

$$z=\sum_{j=1}^{m}w_jx_j+b=\mathbf{w}^T\mathbf{x}+b,\qquad a=\phi(z)$$

- $w_j$ = weights, $b$ = bias, $\phi$ = activation function.

$$\text{Sigmoid: }\sigma(z)=\frac{1}{1+e^{-z}}\qquad \text{ReLU: }\max(0,z)$$

### 3.5 Gradient descent (how models learn)

$$\theta \leftarrow \theta-\eta\,\nabla_\theta J(\theta)$$

- $\eta$ = learning rate, $J$ = cost function, $\nabla_\theta J$ = gradient.
- **Used:** repeated small steps downhill on the cost surface.

### 3.6 Derivation: least-squares line (supervised regression)

Model $\hat{y}=mx+c$. Minimise the sum of squared errors

$$S(m,c)=\sum_{i=1}^{n}(y_i-mx_i-c)^2$$

**Step 1:** $\dfrac{\partial S}{\partial c}=-2\sum(y_i-mx_i-c)=0 \Rightarrow c=\bar{y}-m\bar{x}$

**Step 2:** $\dfrac{\partial S}{\partial m}=-2\sum x_i(y_i-mx_i-c)=0$. Substituting $c$ and simplifying:

$$m=\frac{\sum(x_i-\bar{x})(y_i-\bar{y})}{\sum(x_i-\bar{x})^2}$$

### 3.7 K-Means objective (unsupervised)

$$J=\sum_{k=1}^{K}\sum_{x_i\in C_k}\lVert x_i-\mu_k\rVert^2,\qquad \mu_k=\frac{1}{|C_k|}\sum_{x_i\in C_k}x_i$$

- $C_k$ = cluster $k$, $\mu_k$ = its centroid. K-Means alternately assigns points to the nearest centroid and recomputes centroids to reduce $J$.

### 3.8 Reinforcement learning formulas

**Discounted return**

$$G_t=r_{t+1}+\gamma r_{t+2}+\gamma^2r_{t+3}+\dots=\sum_{k=0}^{\infty}\gamma^k r_{t+k+1},\quad 0\le\gamma\le1$$

**Derivation: why $\gamma<1$ keeps the return finite.** If every reward $\le r_{max}$:

$$G_t\le r_{max}(1+\gamma+\gamma^2+\dots)=\frac{r_{max}}{1-\gamma}$$

(geometric series sum for $\gamma<1$). Small $\gamma$ → short-sighted agent; $\gamma\to1$ → far-sighted agent.

**Q-learning update**

$$Q(s,a)\leftarrow Q(s,a)+\alpha\left[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\right]$$

- $\alpha$ = learning rate, $\gamma$ = discount factor, $s'$ = next state, $r$ = reward. The bracket is the **TD error** (target − current estimate).

### 3.9 Cosine similarity (recommendation systems)

$$\cos(\mathbf{u},\mathbf{v})=\frac{\mathbf{u}\cdot\mathbf{v}}{\lVert\mathbf{u}\rVert\,\lVert\mathbf{v}\rVert}$$

Value near 1 → very similar users/items.

---

## 4. Diagrams and Visual Representations

### 4.1 AI ⊃ ML ⊃ DL

```
┌───────────────────────────────────────────────┐
│  ARTIFICIAL INTELLIGENCE (AI)                 │
│   rules, search, planning, expert systems     │
│  ┌─────────────────────────────────────────┐  │
│  │  MACHINE LEARNING (ML)                  │  │
│  │   regression, trees, SVM, k-means       │  │
│  │  ┌───────────────────────────────────┐  │  │
│  │  │  DEEP LEARNING (DL)               │  │  │
│  │  │   CNN, RNN, Transformers          │  │  │
│  │  └───────────────────────────────────┘  │  │
│  └─────────────────────────────────────────┘  │
└───────────────────────────────────────────────┘
```

### 4.2 Types of Machine Learning

```mermaid
graph TD
    ML[Machine Learning] --> SL[Supervised Learning]
    ML --> UL[Unsupervised Learning]
    ML --> SSL[Semi-supervised Learning]
    ML --> RL[Reinforcement Learning]
    SL --> C[Classification]
    SL --> R[Regression]
    UL --> CL[Clustering]
    UL --> AS[Association]
    UL --> DR[Dimensionality Reduction]
    RL --> MB[Model-based]
    RL --> MF[Model-free: Q-learning]
```

### 4.3 Traditional programming vs ML

```mermaid
flowchart LR
    subgraph Traditional
    A1[Data] --> P1[Program with Rules]
    R1[Rules] --> P1
    P1 --> O1[Output]
    end
    subgraph MachineLearning
    A2[Data] --> P2[Learning Algorithm]
    O2[Known Output] --> P2
    P2 --> M[Model / Rules]
    end
```

### 4.4 ML project workflow

```mermaid
flowchart TD
    A[Define Problem] --> B[Collect Data]
    B --> C[Clean and Preprocess]
    C --> D[Feature Engineering]
    D --> E[Split Train / Test]
    E --> F[Train Model]
    F --> G[Evaluate on Test Data]
    G -->|Poor| D
    G -->|Good| H[Deploy and Monitor]
```

### 4.5 Supervised learning

```
 Labelled Data (x, y) ──► Learning Algorithm ──► Model f(x)
                                                    │
 New input x' ───────────────────────────────────► Prediction ŷ
```

### 4.6 Reinforcement learning loop

```mermaid
flowchart LR
    AG[Agent] -- Action a --> EN[Environment]
    EN -- State s' --> AG
    EN -- Reward r --> AG
```

### 4.7 Neural network (deep learning)

```
Input layer     Hidden layer 1   Hidden layer 2   Output layer
   (x1) ───────►  (h1) ───────►   (g1) ───────►    (ŷ)
   (x2) ───────►  (h2) ───────►   (g2) ───────►
   (x3) ───────►  (h3) ───────►
   Many hidden layers = "Deep" Learning
```

### 4.8 Clustering illustration

```
y │  ●  ●             Cluster 1 (blue)
  │ ● ●●
  │                         ▲ ▲
  │                        ▲ ▲▲    Cluster 2 (red)
  └──────────────────────────────► x
  No labels given; algorithm finds the two groups.
```

---

## 5. Solved Examples

## 5.A Topic: AI, ML and DL

### Basic Example A1 – Identify the technology
**Q.** Classify each as AI only, ML, or DL: (a) a chess program using rules and search, (b) a spam filter trained on emails, (c) a CNN recognising faces.

**Solution:**
(a) **AI only** (rule/search based, no learning). (b) **ML** (learns from labelled emails). (c) **DL** (a neural network with many layers). All three are AI.

### Basic Example A2 – Mitchell's T, P, E
**Q.** Identify T, P, E for a spam filter.

| Element | Answer |
|---|---|
| **T** (Task) | Classifying emails as spam/not spam |
| **P** (Performance) | Percentage of emails classified correctly |
| **E** (Experience) | A dataset of emails labelled spam/not spam |

### Intermediate Example A3 – Rule-based vs ML
**Q.** A thermostat turns on the heater if temperature $<18^\circ C$. Is it ML? Compare with a model predicting tomorrow's energy use.

**Solution:** The thermostat uses a **fixed rule** written by a human, so it is AI (control) but not ML. The energy model learns the pattern from historical data (temperature, day, usage), so it is ML. The difference is that ML *derives the rule from data*.

### Intermediate Example A4 – Neuron forward pass
**Q.** $\mathbf{x}=[2,1]$, $\mathbf{w}=[0.5,-1]$, $b=0.5$. Find output with sigmoid and ReLU.

**Solution:**
$z=0.5(2)+(-1)(1)+0.5=1-1+0.5=0.5$
Sigmoid: $\sigma(0.5)=\dfrac{1}{1+e^{-0.5}}=\dfrac{1}{1+0.6065}=0.6225$
ReLU: $\max(0,0.5)=0.5$

### University Example A5 – Why DL beats classical ML on images
**Q.** Explain with an example why DL needs no manual feature engineering but classical ML does.

**Solution:** For recognising cats, classical ML needs an engineer to design features (edge histograms, colour, texture) and then feeds them to a classifier such as SVM. Quality depends on feature design. A CNN receives raw pixels; layer 1 learns edges, layer 2 learns shapes (ears, whiskers), deeper layers learn the whole cat. Features and classifier are learned **together** by backpropagation. This is **representation learning**, which is the main strength of DL. The cost is more data (often lakhs of images) and GPU computing.

### University Example A6 – Evaluation numerical
**Q.** A disease classifier gives TP = 40, FP = 10, FN = 5, TN = 45. Find accuracy, precision, recall, F1.

**Solution:**
Total $=40+10+5+45=100$
Accuracy $=\dfrac{40+45}{100}=0.85$
Precision $=\dfrac{40}{40+10}=0.80$
Recall $=\dfrac{40}{40+5}=0.8889$
F1 $=\dfrac{2(40)}{2(40)+10+5}=\dfrac{80}{95}=0.8421$

---

## 5.B Topic: Types of Machine Learning

### Basic Example B1 – Identify the type
**Q.** Name the ML type: (a) predicting house price from labelled sales, (b) grouping customers without labels, (c) a robot learning to walk by rewards.

**Solution:** (a) Supervised (regression). (b) Unsupervised (clustering). (c) Reinforcement learning.

### Basic Example B2 – Classification or regression?
**Q.** Decide for: (a) predicting tomorrow's temperature, (b) deciding whether a tumour is malignant, (c) predicting a student's marks.

**Solution:** (a) Regression (continuous). (b) Classification (two classes). (c) Regression.

### Intermediate Example B3 – Simple linear regression (supervised)
**Q.** Data: $(1,2),(2,3),(3,4),(4,6)$. Fit $\hat{y}=mx+c$ and predict for $x=5$.

**Solution:**
$\bar{x}=2.5,\ \bar{y}=3.75$

| $x$ | $y$ | $x-\bar{x}$ | $y-\bar{y}$ | product | $(x-\bar{x})^2$ |
|---|---|---|---|---|---|
| 1 | 2 | −1.5 | −1.75 | 2.625 | 2.25 |
| 2 | 3 | −0.5 | −0.75 | 0.375 | 0.25 |
| 3 | 4 | 0.5 | 0.25 | 0.125 | 0.25 |
| 4 | 6 | 1.5 | 2.25 | 3.375 | 2.25 |
| | | | **Sum** | **6.5** | **5** |

$m=\dfrac{6.5}{5}=1.3,\quad c=3.75-1.3(2.5)=0.5$
Model: $\hat{y}=0.5+1.3x$. For $x=5$: $\hat{y}=0.5+6.5=\mathbf{7.0}$.

### Intermediate Example B4 – K-Means one-dimensional (unsupervised)
**Q.** Points: 1, 2, 3, 10, 11, 12. $K=2$, initial centroids $\mu_1=1,\ \mu_2=10$.

**Solution:**
*Iteration 1 – assign:* 1, 2, 3 are nearer to 1 → $C_1=\{1,2,3\}$; 10, 11, 12 nearer to 10 → $C_2=\{10,11,12\}$.
*Update:* $\mu_1=\frac{1+2+3}{3}=2,\quad \mu_2=\frac{10+11+12}{3}=11$.
*Iteration 2 – assign:* same clusters, so centroids do not change → **converged**.
Final: $C_1=\{1,2,3\}$ with $\mu_1=2$, $C_2=\{10,11,12\}$ with $\mu_2=11$.

### University Example B5 – Q-learning update (reinforcement)
**Q.** $Q(s,a)=2.0$, $\alpha=0.5$, $\gamma=0.9$, reward $r=1$, $\max_{a'}Q(s',a')=4$. Find the new $Q(s,a)$.

**Solution:**
Target $=r+\gamma\max Q(s',a')=1+0.9(4)=4.6$
TD error $=4.6-2.0=2.6$
New $Q=2.0+0.5(2.6)=\mathbf{3.3}$

### University Example B6 – Discounted return
**Q.** Rewards $r_1=1,\ r_2=2,\ r_3=3$. Find return $G_0$ for $\gamma=0.5$ and $\gamma=0.9$.

**Solution:**
$\gamma=0.5$: $G_0=1+0.5(2)+0.25(3)=1+1+0.75=\mathbf{2.75}$
$\gamma=0.9$: $G_0=1+0.9(2)+0.81(3)=1+1.8+2.43=\mathbf{5.23}$
Higher $\gamma$ gives more weight to future rewards.

---

## 5.C Topic: Applications of Machine Learning

### Basic Example C1 – Match application to type

| Application | ML type |
|---|---|
| Email spam detection | Supervised (classification) |
| Customer segmentation | Unsupervised (clustering) |
| AlphaGo playing Go | Reinforcement |
| Face grouping with a few tagged photos | Semi-supervised |

### Basic Example C2 – Domain applications
**Q.** Give one ML application each in healthcare, banking and agriculture.

**Solution:** Healthcare: detecting tumours in X-rays. Banking: credit card fraud detection. Agriculture: identifying crop disease from leaf images.

### Intermediate Example C3 – Choosing the approach
**Q.** Choose the ML approach for each scenario.

| Scenario | Approach | Reason |
|---|---|---|
| Predict loan default (past labelled records) | Supervised classification | Labels available |
| Find unusual transactions with no fraud labels | Unsupervised anomaly detection | No labels |
| Train a trading bot using profit/loss feedback | Reinforcement learning | Reward-based |
| 10,000 documents, only 200 labelled | Semi-supervised | Few labels |

### Intermediate Example C4 – Recommendation via cosine similarity
**Q.** Two users rated three movies: $u=(5,3,0)$, $v=(4,2,1)$. Compute similarity.

**Solution:**
$u\cdot v=20+6+0=26$
$\lVert u\rVert=\sqrt{34}=5.831,\quad \lVert v\rVert=\sqrt{21}=4.583$
$\cos=\dfrac{26}{5.831\times4.583}=\dfrac{26}{26.72}=\mathbf{0.973}$
Very similar tastes, so movies liked by $v$ can be recommended to $u$.

### University Example C5 – Design an ML solution
**Q.** Describe how you would build a loan-default prediction system.

**Solution:**
1. **Problem:** binary classification (default / no default).
2. **Data:** past loans with income, age, credit history, amount, outcome (label).
3. **Preprocessing:** handle missing values, encode categories, normalise numbers.
4. **Split:** 80% train, 20% test.
5. **Model:** logistic regression or decision tree (interpretable for banks).
6. **Evaluate:** recall matters because missing a defaulter is costly; also check precision, F1.
7. **Deploy and monitor** for data drift; retrain periodically.

### University Example C6 – Model choice in medical screening
**Q.** Among 50 diseased patients, Model A gives TP = 30, FN = 20, FP = 5. Model B gives TP = 45, FN = 5, FP = 25. Which is better for screening?

**Solution:**

| Metric | Model A | Model B |
|---|---|---|
| Precision | $30/35=0.857$ | $45/70=0.643$ |
| Recall | $30/50=0.60$ | $45/50=0.90$ |
| F1 | $60/85=0.706$ | $90/120=0.75$ |

For **screening**, missing a sick patient (FN) is more dangerous than a false alarm (FP), so **Model B** is preferred (higher recall, higher F1).

---

## 6. Algorithms and Python Implementation

### 6.1 Supervised Learning – Simple Linear Regression

**Explanation:** Learn a line $\hat{y}=mx+c$ from labelled data using the least-squares formulas.

**Pseudocode**
```
INPUT  : training pairs (x_i, y_i), i = 1..n
1. Compute x_mean and y_mean
2. m = Σ(x_i - x_mean)(y_i - y_mean) / Σ(x_i - x_mean)²
3. c = y_mean - m * x_mean
4. For new x: predict y = c + m*x
```

**Dry run** (data of Example B3): $\bar{x}=2.5$, $\bar{y}=3.75$ → numerator 6.5, denominator 5 → $m=1.3$, $c=0.5$ → prediction at $x=5$ is 7.0.

```python
x = [1, 2, 3, 4]
y = [2, 3, 4, 6]
n = len(x)
x_mean = sum(x) / n
y_mean = sum(y) / n
num = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y))
den = sum((xi - x_mean) ** 2 for xi in x)
m = num / den
c = y_mean - m * x_mean
print(f"slope m = {m:.2f}, intercept c = {c:.2f}")
print(f"prediction for x=5: {c + m * 5:.2f}")
```

**Output**
```
slope m = 1.30, intercept c = 0.50
prediction for x=5: 7.00
```
**Explanation:** The model learned $y=0.5+1.3x$, matching our hand calculation.
**Complexity:** Time $O(n)$, Space $O(1)$ (single pass over data).

### 6.2 Unsupervised Learning – K-Means (1-D)

**Pseudocode**
```
INPUT  : data points, K, initial centroids
REPEAT
    1. Assignment: assign each point to the nearest centroid
    2. Update    : recompute each centroid as the mean of its cluster
UNTIL centroids do not change (or max iterations reached)
```

**Dry run** (points 1,2,3,10,11,12; centroids 1 and 10): iteration 1 gives clusters {1,2,3}, {10,11,12} and new centroids 2, 11. Iteration 2 gives the same result, so stop.

```python
points = [1, 2, 3, 10, 11, 12]
centroids = [1.0, 10.0]
for it in range(1, 11):
    clusters = [[], []]
    for p in points:
        nearest = 0 if abs(p - centroids[0]) <= abs(p - centroids[1]) else 1
        clusters[nearest].append(p)
    new_centroids = [sum(c) / len(c) for c in clusters]
    print(f"Iteration {it}: clusters={clusters}, centroids={new_centroids}")
    if new_centroids == centroids:
        print("Converged!")
        break
    centroids = new_centroids
```

**Output**
```
Iteration 1: clusters=[[1, 2, 3], [10, 11, 12]], centroids=[2.0, 11.0]
Iteration 2: clusters=[[1, 2, 3], [10, 11, 12]], centroids=[2.0, 11.0]
Converged!
```
**Explanation:** No labels were used, yet the algorithm found two natural groups.
**Complexity:** $O(n\cdot K\cdot I)$ time for $I$ iterations (per dimension factor $d$ for $d$-dimensional data), $O(n+K)$ space.

### 6.3 Reinforcement Learning – Q-Learning on a corridor

**Setup:** States 0–4 in a line; state 4 is the goal (reward +1). Actions: left, right. $\alpha=0.5,\ \gamma=0.9$. (To keep output fixed, this version sweeps all state–action pairs instead of choosing random actions.)

**Pseudocode**
```
Initialise Q(s,a) = 0 for all s, a
REPEAT many times
    FOR each non-terminal state s and action a
        (s', r) = take action a in s
        Q(s,a) = Q(s,a) + α [ r + γ·max Q(s',·) − Q(s,a) ]
```

**Dry run:** Sweep 1: only $Q(3,\text{right})$ changes: $0+0.5(1+0-0)=0.5$. Sweep 2: $Q(3,\text{right})=0.5+0.5(1-0.5)=0.75$, and $Q(2,\text{right})=0.5(0+0.9\times0.5)=0.225$. Values keep rising until they settle at $\gamma^k$ values.

```python
alpha, gamma = 0.5, 0.9
Q = [[0.0, 0.0] for _ in range(5)]      # columns: [left, right]
def step(s, a):
    s2 = max(0, s - 1) if a == 0 else s + 1
    return s2, (1.0 if s2 == 4 else 0.0)
for sweep in range(50):
    for s in range(4):                  # non-terminal states
        for a in (0, 1):
            s2, r = step(s, a)
            best_next = 0.0 if s2 == 4 else max(Q[s2])
            Q[s][a] += alpha * (r + gamma * best_next - Q[s][a])
for s in range(4):
    print(f"State {s}: left={Q[s][0]:.3f}, right={Q[s][1]:.3f}")
```

**Output**
```
State 0: left=0.656, right=0.729
State 1: left=0.656, right=0.810
State 2: left=0.729, right=0.900
State 3: left=0.810, right=1.000
```
**Explanation:** "Right" has the higher Q-value in every state, so the learned policy is *always move right*. Values decay by a factor of $\gamma=0.9$ per step away from the goal ($1.0\to0.9\to0.81\to0.729$).
**Complexity:** $O(S\cdot A\cdot \text{sweeps})$ time; $O(S\cdot A)$ space for the Q-table.

---

## 7. Comparison Tables

### 7.1 AI vs ML vs DL

| Basis | AI | ML | DL |
|---|---|---|---|
| Meaning | Machines mimicking human intelligence | Machines learning from data | Multi-layer neural networks learning from data |
| Scope | Widest | Subset of AI | Subset of ML |
| Data need | May need none (rules) | Moderate | Very large |
| Feature engineering | Manual rules | Usually manual | Automatic |
| Hardware | Normal CPU | CPU | GPU/TPU |
| Interpretability | High (rules) | Medium | Low (black box) |
| Examples | Expert systems, chess search | Decision tree, SVM | CNN, Transformer |

### 7.2 Traditional programming vs Machine Learning

| Basis | Traditional | Machine Learning |
|---|---|---|
| Input | Data + rules | Data + answers |
| Output | Answers | Rules (model) |
| Adaptability | Rules changed manually | Retrains on new data |
| Best for | Well-defined logic | Complex patterns |

### 7.3 Supervised vs Unsupervised vs Semi-supervised vs Reinforcement

| Basis | Supervised | Unsupervised | Semi-supervised | Reinforcement |
|---|---|---|---|---|
| Data | Fully labelled | Unlabelled | Few labelled + many unlabelled | No dataset; interaction |
| Feedback | Correct answer | None | Partial labels | Reward / penalty |
| Goal | Predict output | Discover structure | Better prediction using both | Maximise cumulative reward |
| Tasks | Classification, regression | Clustering, association | Classification with few labels | Control, games |
| Algorithms | SVM, trees, regression | K-Means, PCA | Self-training, label propagation | Q-learning, DQN |
| Example | Spam detection | Customer segments | Image labelling | AlphaGo |

### 7.4 Classification vs Regression

| Basis | Classification | Regression |
|---|---|---|
| Output | Discrete category | Continuous value |
| Example | Fraud / not fraud | House price |
| Metrics | Accuracy, precision, recall, F1 | MSE, RMSE, MAE, $R^2$ |
| Algorithms | Logistic regression, trees | Linear regression |

### 7.5 Classification vs Clustering

| Basis | Classification | Clustering |
|---|---|---|
| Learning type | Supervised | Unsupervised |
| Labels | Predefined | Not available |
| Number of groups | Known | Often unknown |
| Example | Spam / not spam | Customer segmentation |

---

## 8. Exam Questions and Answers

> All questions below are **practice / expected questions** generated for revision. They are **not** previous-year questions.

## 8.A Topic: AI, ML and DL

### 2-Mark Questions

**Q1. Define Artificial Intelligence.**
**Ans.** AI is the branch of computer science that creates machines capable of performing tasks requiring human intelligence such as reasoning, learning, perception and decision making.

**Q2. Define Machine Learning (Mitchell).**
**Ans.** A program learns from experience E with respect to tasks T and performance measure P if its performance on T, measured by P, improves with experience E.

**Q3. What is Deep Learning?**
**Ans.** Deep Learning is a subset of ML that uses neural networks with many hidden layers to learn features automatically from raw data.

**Q4. State the relation between AI, ML and DL.**
**Ans.** DL is a subset of ML, and ML is a subset of AI: $DL\subset ML\subset AI$.

### 5-Mark Questions

**Q5. Differentiate between traditional programming and Machine Learning.**
**Ans.** Traditional programming takes data and hand-written rules and produces answers. ML takes data and known answers and produces rules (a model). Traditional programs need manual changes when conditions change, while ML models can be retrained on new data. Traditional programming suits clearly defined logic (payroll); ML suits complex pattern tasks (image recognition). *(Add the table from 7.2 for full marks.)*

**Q6. Explain the working of a neuron and why depth matters in DL.**
**Ans.** A neuron computes $z=\mathbf{w}^T\mathbf{x}+b$ and passes it through an activation $\phi(z)$. Many neurons form a layer; stacking several hidden layers lets the network build complex features from simple ones (edges → shapes → objects). Weights are learned by backpropagation and gradient descent. *(Add diagram 4.7.)*

### 10-Mark Question

**Q7. Explain AI, ML and DL with relationships, differences and examples.**
**Ans.**
1. **AI** (definition, Turing test, narrow/general/super AI, examples: expert systems, chess search).
2. **ML** (Samuel and Mitchell definitions; T, P, E; workflow: data → model → loss → training → testing).
3. **DL** (neural networks with many layers; CNN, RNN; automatic features; needs big data and GPU).
4. **Relationship:** draw the nested diagram from 4.1.
5. **Differences:** present table 7.1.
6. **Examples:** spam filter (ML), face recognition (DL), rule-based diagnosis system (AI only).
7. **Conclusion:** DL gives highest accuracy on unstructured data but needs the most data and computing; classical ML is better for small structured datasets.

### Numerical Questions

**N1.** A spam filter gives TP = 90, FP = 10, FN = 30, TN = 870. Find accuracy, precision, recall, F1 and specificity.
**Solution.** Total $=1000$.
Accuracy $=\frac{90+870}{1000}=0.96$
Precision $=\frac{90}{100}=0.90$
Recall $=\frac{90}{120}=0.75$
F1 $=\frac{2(90)}{2(90)+10+30}=\frac{180}{220}=0.8182$
Specificity $=\frac{TN}{TN+FP}=\frac{870}{880}=0.9886$
*Note:* accuracy is high mainly because most emails are not spam; recall (0.75) shows 25% of spam is missed.

**N2.** A neuron has $\mathbf{x}=[1,2,3]$, $\mathbf{w}=[0.2,-0.1,0.4]$, $b=-0.3$. Find its output with ReLU and sigmoid.
**Solution.** $z=0.2(1)-0.1(2)+0.4(3)-0.3=0.2-0.2+1.2-0.3=0.9$
ReLU: $0.9$. Sigmoid: $\frac{1}{1+e^{-0.9}}=\frac{1}{1+0.4066}=0.7109$.

---

## 8.B Topic: Types of Machine Learning

### 2-Mark Questions

**Q1. What is supervised learning?**
**Ans.** Learning from labelled data $(x,y)$ to learn a mapping $f:X\to Y$ that predicts outputs for new inputs.

**Q2. What is unsupervised learning? Give two tasks.**
**Ans.** Learning from unlabelled data to find hidden patterns. Tasks: clustering and association rule mining (also dimensionality reduction).

**Q3. What is semi-supervised learning?**
**Ans.** Learning from a small labelled set together with a large unlabelled set, reducing labelling cost.

**Q4. Define reinforcement learning and the exploration–exploitation trade-off.**
**Ans.** RL is learning by an agent interacting with an environment to maximise cumulative reward. Exploration tries new actions to find better rewards; exploitation uses the best action known so far. A good agent balances both.

### 5-Mark Questions

**Q5. Differentiate classification and regression with examples.**
**Ans.** Classification predicts a discrete label (tumour: malignant/benign); regression predicts a continuous value (house price). Metrics: accuracy, F1 vs MSE, RMSE. Algorithms: logistic regression, trees vs linear regression. *(Add table 7.4.)*

**Q6. Explain the components of reinforcement learning.**
**Ans.** Agent (learner), environment (world), state $s$, action $a$, reward $r$, policy $\pi$ (state → action mapping) and value function (expected future reward). The agent observes $s$, takes $a$, receives $r$ and moves to $s'$; the loop repeats to learn $\pi$ maximising $G_t$. *(Add diagram 4.6.)*

### 10-Mark Question

**Q7. Explain the types of Machine Learning with diagrams, examples, advantages and disadvantages.**
**Ans.**
1. Draw diagram 4.2 (ML tree).
2. **Supervised:** definition, labelled data, classification and regression, algorithms, example (spam), advantages/disadvantages.
3. **Unsupervised:** definition, clustering, association, dimensionality reduction, example (customer segmentation).
4. **Semi-supervised:** few labels + many unlabelled, self-training, example (image labelling).
5. **Reinforcement:** agent–environment diagram 4.6, reward, policy, example (AlphaGo).
6. Present the comparison table 7.3.
7. Conclude by stating that the choice of type depends on availability of labels and the nature of the problem.

### Numerical Questions

**N1.** Fit a line to $(1,3),(2,5),(3,8)$, predict at $x=4$ and compute MSE on the training data.
**Solution.** $\bar{x}=2$, $\bar{y}=\frac{16}{3}=5.333$.
$\sum(x-\bar{x})(y-\bar{y})=(-1)(-2.333)+0+(1)(2.667)=5$, $\sum(x-\bar{x})^2=2$
$m=2.5$, $c=5.333-2.5(2)=0.333$
Predict $x=4$: $0.333+10=10.333$.
Predictions: 2.833, 5.333, 7.833 → errors 0.167, −0.333, 0.167 → squares 0.0278, 0.1111, 0.0278 → SSE $=0.1667$, MSE $=0.1667/3=0.0556$.

**N2.** K-Means with $K=2$ on $(1,1),(2,1),(4,3),(5,4)$ with initial centroids $(1,1)$ and $(5,4)$. Find final clusters and $J$.
**Solution.** *Iteration 1:* $(1,1)\to C_1$ (distance 0). $(2,1)$: to $C_1$ = 1, to $C_2=\sqrt{9+9}=4.24\to C_1$. $(4,3)$: to $C_1=\sqrt{13}=3.61$, to $C_2=\sqrt2=1.41\to C_2$. $(5,4)\to C_2$.
New centroids: $C_1=(1.5,\,1)$, $C_2=(4.5,\,3.5)$.
*Iteration 2:* assignments unchanged (e.g., $(4,3)$: to $C_1=3.20$, to $C_2=0.71$) → converged.
$J=[0.5^2+0.5^2]+[(0.5^2+0.5^2)+(0.5^2+0.5^2)]=0.5+1.0=\mathbf{1.5}$

**N3.** $Q(s,a)=5$, $\alpha=0.2$, $\gamma=0.9$, $r=-1$, $\max Q(s',\cdot)=6$. Find updated $Q$.
**Solution.** Target $=-1+0.9(6)=4.4$; TD error $=4.4-5=-0.6$; new $Q=5+0.2(-0.6)=\mathbf{4.88}$.

---

## 8.C Topic: Applications of Machine Learning

### 2-Mark Questions

**Q1. Name two applications of ML in healthcare.**
**Ans.** Disease detection from medical images (X-ray/MRI) and patient risk or drug-response prediction.

**Q2. How does ML help in fraud detection?**
**Ans.** A model learns normal transaction behaviour (or labelled fraud patterns) and flags transactions that deviate, in real time.

**Q3. What is a recommendation system?**
**Ans.** A system that suggests items (movies, products) to users based on user behaviour and item/user similarity, e.g., Netflix and Amazon.

**Q4. Which ML type is used for self-driving cars?**
**Ans.** Mainly DL (supervised, for perception such as detecting pedestrians) and reinforcement learning (for decision making and control).

### 5-Mark Questions

**Q5. Explain any five applications of ML.**
**Ans.** (1) Healthcare: tumour detection. (2) Banking: credit scoring, fraud detection. (3) E-commerce: recommendations. (4) NLP: translation, chatbots, sentiment analysis. (5) Transport: self-driving, traffic prediction. Give the ML type used for each (table 2.5).

**Q6. Explain how a recommendation system works.**
**Ans.** Collect user–item ratings; compute similarity between users (cosine similarity) or items (collaborative filtering); find similar users; recommend items they liked that the target user has not seen. Content-based filtering uses item features instead. Hybrid systems combine both.

### 10-Mark Question

**Q7. Describe the steps of building an ML application with an example (e.g., spam detection).**
**Ans.**
1. Problem definition (classification: spam / not spam).
2. Data collection (labelled emails).
3. Preprocessing (remove stop words, tokenise, convert to numeric vectors such as TF-IDF).
4. Feature engineering.
5. Split into train and test sets.
6. Choose a model (Naive Bayes / logistic regression).
7. Train, then evaluate with precision, recall, F1.
8. Tune and retrain if performance is poor (flowchart 4.4).
9. Deploy and monitor.
10. Challenges: imbalanced classes, evolving spam, privacy.

### Numerical Questions

**N1.** Users $u=(4,0,5,1)$ and $v=(5,5,4,0)$. Find cosine similarity.
**Solution.** $u\cdot v=20+0+20+0=40$; $\lVert u\rVert=\sqrt{42}=6.481$; $\lVert v\rVert=\sqrt{66}=8.124$.
$\cos=\frac{40}{6.481\times8.124}=\frac{40}{52.65}=\mathbf{0.76}$ (moderately similar).

**N2.** For a fraud model, false positive costs ₹10 and false negative costs ₹500. Model X: FP = 50, FN = 10. Model Y: FP = 200, FN = 2. Which model is cheaper?
**Solution.** Cost X $=50(10)+10(500)=500+5000=₹5500$. Cost Y $=200(10)+2(500)=2000+1000=₹3000$. **Model Y** is cheaper (it catches more fraud despite more false alarms).

---

## 9. Unit Revision

### 9.1 Important Definitions

- **AI:** machines performing tasks that need human intelligence.
- **ML:** computers learning from data without explicit programming (Samuel); improving at T measured by P with experience E (Mitchell).
- **DL:** ML with multi-layer neural networks and automatic feature learning.
- **Supervised:** labelled data, predicts output.
- **Unsupervised:** unlabelled data, finds structure.
- **Semi-supervised:** few labels + many unlabelled.
- **Reinforcement:** agent learns policy to maximise cumulative reward.
- **Overfitting:** fits training data too closely, fails on new data.

### 9.2 Important Formulas

| Formula | Use |
|---|---|
| $MSE=\frac1n\sum(y-\hat y)^2$ | Regression error |
| $Acc,\ P,\ R,\ F1=\frac{2TP}{2TP+FP+FN}$ | Classification metrics |
| $z=\mathbf w^T\mathbf x+b,\ a=\phi(z)$ | Neuron |
| $\theta\leftarrow\theta-\eta\nabla J$ | Gradient descent |
| $m=\frac{\sum(x-\bar x)(y-\bar y)}{\sum(x-\bar x)^2},\ c=\bar y-m\bar x$ | Least-squares line |
| $J=\sum\sum\lVert x-\mu_k\rVert^2$ | K-Means objective |
| $G_t=\sum\gamma^k r_{t+k+1}$ | Discounted return |
| $Q\leftarrow Q+\alpha[r+\gamma\max Q'-Q]$ | Q-learning |
| $\cos=\frac{u\cdot v}{\lVert u\rVert\lVert v\rVert}$ | Similarity |

### 9.3 Important Diagrams
Nested AI ⊃ ML ⊃ DL (4.1) · ML types tree (4.2) · Traditional vs ML (4.3) · ML workflow (4.4) · RL agent–environment loop (4.6) · Neural network (4.7).

### 9.4 Important Algorithms
Linear regression (least squares) · K-Means · Q-learning. Know the pseudocode and one dry run for each.

### 9.5 Quick Revision Notes

- **AI** is the widest field; **ML** learns from data; **DL** uses deep neural networks.
- **Traditional:** data + rules → answers. **ML:** data + answers → rules.
- Supervised = labels (classification/regression). Unsupervised = no labels (clustering, association, dimensionality reduction). Semi-supervised = few labels. RL = rewards.
- Accuracy can mislead on imbalanced data; use precision, recall, F1.
- Medical screening favours **recall**; spam filtering often favours **precision**.
- DL needs big data and GPUs but removes manual feature engineering.

### 9.6 Common Mistakes

1. Saying "ML and AI are the same". ML is a subset of AI.
2. Calling DL a separate field instead of a subset of ML.
3. Confusing classification (discrete) with regression (continuous), or clustering with classification.
4. Treating logistic regression as regression. It is a **classification** algorithm (Unit 3).
5. Using accuracy alone for imbalanced datasets.
6. Forgetting to define symbols in formulas.
7. Writing only the definition for 10-mark questions with no diagram, example or table.

### 9.7 Extra Important 2-Mark Questions (practice / expected)

**Q1. Give the difference between precision and recall.**
**Ans.** Precision is the fraction of predicted positives that are actually positive, $TP/(TP+FP)$. Recall is the fraction of actual positives that are found, $TP/(TP+FN)$.

**Q2. What is overfitting?**
**Ans.** When a model learns noise and details of the training data so well that it performs poorly on unseen data.

**Q3. Name any two clustering algorithms.**
**Ans.** K-Means and Hierarchical Agglomerative Clustering.

**Q4. What is a reward in RL?**
**Ans.** A numerical feedback signal from the environment indicating how good the agent's action was.

### 9.8 Extra Important 5-Mark Questions (practice / expected)

**Q1. Write the advantages and disadvantages of Machine Learning.**
**Ans.**
*Advantages:* automates tasks and decisions; handles large, complex data; improves with experience; finds hidden patterns; scalable.
*Disadvantages:* needs large quality data; time and computation cost; risk of bias and overfitting; limited interpretability (especially DL); errors can be hard to diagnose.

**Q2. Compare supervised and unsupervised learning.**
**Ans.** Supervised uses labelled data, predicts known outputs (classification/regression) and is evaluated using accuracy or MSE (example: spam detection). Unsupervised uses unlabelled data, discovers structure (clustering, association) and is harder to evaluate (example: customer segmentation). *(Add table 7.3.)*

### 9.9 Extra Important 10-Mark Question (practice / expected)

**Q1. Explain Reinforcement Learning in detail with its components, working loop, Q-learning and an example.**
**Ans.**
1. Definition and intuition (trial and error, delayed reward).
2. Components: agent, environment, state, action, reward, policy, value function.
3. Diagram 4.6.
4. Exploration vs exploitation (ε-greedy).
5. Return $G_t$ and discount factor $\gamma$.
6. Q-learning update formula with symbol explanation.
7. Worked numerical: $Q=2,\alpha=0.5,\gamma=0.9,r=1,\max Q'=4\Rightarrow Q=3.3$.
8. Algorithm (pseudocode 6.3) and applications (AlphaGo, robotics).
9. Advantages and disadvantages.

### 9.10 Numerical Practice with Solutions

**P1.** TP = 70, FP = 30, FN = 10, TN = 90. Find accuracy and F1.
**Solution.** Total $=200$. Accuracy $=\frac{160}{200}=0.80$. F1 $=\frac{140}{140+30+10}=\frac{140}{180}=0.7778$.

**P2.** Rewards 2, 0, 4 with $\gamma=0.5$. Find $G_0$.
**Solution.** $G_0=2+0.5(0)+0.25(4)=2+0+1=\mathbf{3}$.

**P3.** Fit $y=mx+c$ to $(1,1),(2,2),(3,4)$ and predict at $x=4$.
**Solution.** $\bar x=2,\ \bar y=\frac73=2.333$. $\sum(x-\bar x)(y-\bar y)=(-1)(-1.333)+0+(1)(1.667)=3$; $\sum(x-\bar x)^2=2$. $m=1.5$, $c=2.333-3=-0.667$. Predict at $x=4$: $-0.667+6=\mathbf{5.333}$.

**P4.** One K-Means step: points 2, 4, 6, 20, 22 with centroids 2 and 20. Give the new centroids.
**Solution.** $C_1=\{2,4,6\}$ (6 is nearer to 2: distance 4 vs 14), $C_2=\{20,22\}$. New centroids: $\mu_1=\frac{12}{3}=4$, $\mu_2=\frac{42}{2}=21$.

---

## 10. Final Syllabus Checklist

| ✔ | Syllabus topic | Where covered |
|---|---|---|
| ✅ | Introduction to Artificial Intelligence | 2.1, 5.A, 8.A |
| ✅ | Introduction to Machine Learning | 2.2, 3, 5.A, 6, 8.A |
| ✅ | Introduction to Deep Learning | 2.3, 3.4, 5.A, 8.A |
| ✅ | AI vs ML vs DL relationship | 4.1, 7.1 |
| ✅ | Types of ML: Supervised Learning | 2.4.1, 5.B, 6.1 |
| ✅ | Types of ML: Unsupervised Learning | 2.4.2, 5.B, 6.2 |
| ✅ | Types of ML: Semi-supervised Learning | 2.4.3, 7.3, 8.B |
| ✅ | Types of ML: Reinforcement Learning | 2.4.4, 3.8, 5.B, 6.3 |
| ✅ | Applications of Machine Learning | 2.5, 5.C, 8.C |
| ✅ | Formulas, derivations, diagrams, comparison tables | 3, 4, 7 |
| ✅ | 2/5/10-mark questions and numericals with answers | 8, 9 |
