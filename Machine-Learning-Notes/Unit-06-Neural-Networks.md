# Unit 6 – Artificial Neural Networks

> **Syllabus:** Neurons and Biological Motivation · Linear Threshold Units · Perceptrons · Representational Limitations · Gradient Descent Training · Multilayer Networks · Backpropagation · Hidden Layers · Intermediate and Distributed Representations · Overfitting · Learning Network Structure · Recurrent Networks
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

An **Artificial Neural Network (ANN)** is a computational model, inspired by the brain, made of many simple processing units (neurons) connected by weighted links. By adjusting the weights from training data, the network learns to map inputs to outputs. ANNs can learn **non-linear, complex functions** and are the foundation of **Deep Learning** (Unit 1).

**Importance:** ANNs power image recognition, speech recognition, language models and many other applications. This unit connects earlier ideas: the single neuron generalises **logistic regression** (Unit 3), training uses **gradient descent** (Unit 3), and the chain rule gives **backpropagation**.

**Overview of topics**

| Topic | One-line summary |
|---|---|
| Neurons, biological motivation | The brain's neuron inspires the artificial neuron |
| Linear threshold unit | Weighted sum + threshold → binary output |
| Perceptron | A trainable LTU with a simple learning rule |
| Representational limitations | A single perceptron cannot learn XOR |
| Gradient-descent training | Minimise squared error using the delta rule |
| Multilayer networks | Hidden layers + non-linear units give power |
| Backpropagation | Gradient descent for multilayer networks (chain rule) |
| Hidden layers | Learn new features in between input and output |
| Intermediate / distributed representations | Hidden units form internal codes shared across concepts |
| Overfitting | Too-flexible network memorises noise; remedies |
| Learning network structure | Choosing / growing / pruning the architecture |
| Recurrent networks | Feedback connections give memory for sequences |

---

## 2. Detailed Theory

### 2.1 Neurons and Biological Motivation

**Biological neuron:** the basic cell of the nervous system.

| Part | Function |
|---|---|
| **Dendrites** | Receive signals from other neurons |
| **Soma (cell body)** | Sums the incoming signals; if the total exceeds a threshold, the neuron "fires" |
| **Axon** | Carries the output (electrical pulse) away from the cell body |
| **Synapse** | Junction between an axon and another neuron's dendrite; its strength determines how strongly the signal is passed on (this is what is "learned") |

**Facts (approximate textbook figures):** the human brain has about **10¹¹ neurons**, each connected to about **10⁴ others**; a neuron switches in about **10⁻³ s** (slow compared with a computer's 10⁻¹⁰ s), yet the brain recognises a face in about 0.1 s — which suggests **massively parallel** processing with only about 100 sequential steps.

**Biological motivation for ANNs:** (1) many simple units working in parallel, (2) learning by adjusting connection strengths, (3) distributed storage of knowledge, (4) tolerance to noise and damage.

**Correspondence**

| Biological | Artificial |
|---|---|
| Dendrites | Inputs $x_i$ |
| Synapse strength | Weights $w_i$ |
| Soma (summing + threshold) | Weighted sum + activation function |
| Axon | Output $o$ |
| Learning | Adjusting the weights |

**Note:** ANNs are only a *loose* simplification of the brain; real neurons are far more complex.

**Characteristics of problems suited to ANNs:** instances represented by many attribute–value pairs (possibly noisy, real-valued); target may be discrete, real-valued or a vector; long training time acceptable; fast evaluation required; human understanding of the learned function not essential.

---

### 2.2 Linear Threshold Units (LTU)

**Definition:** *A linear threshold unit computes a weighted sum of its inputs and outputs 1 if the sum exceeds a threshold, otherwise 0 (or −1).*

$$net=w_0+\sum_{i=1}^{n}w_ix_i=\mathbf{w}\cdot\mathbf{x},\qquad o=\begin{cases}1 & net>0\\0 & \text{otherwise}\end{cases}$$

- $w_0$ is the **bias** (equal to minus the threshold θ); it is handled by adding a constant input $x_0=1$.
- The **activation function** is the **step (threshold) function**.
- **Geometric meaning:** the LTU divides the input space with the hyperplane $\mathbf{w}\cdot\mathbf{x}=0$; points on one side give 1, the other side 0. It is therefore a **linear classifier** (Unit 3).

**Logic gates with LTUs** (inputs 0/1, output 1 if net > 0)

| Gate | Weights $(w_1,w_2)$ | Bias $w_0$ |
|---|---|---|
| AND | (1, 1) | −1.5 |
| OR | (1, 1) | −0.5 |
| NOT | (−1) | +0.5 |
| NAND | (−1, −1) | +1.5 |

**Limitation:** only linearly separable functions can be represented (XOR cannot).

---

### 2.3 Perceptrons

**Definition:** *A perceptron (Rosenblatt, 1958) is a single LTU with weights that are learned from training examples; it is the simplest neural-network classifier for linearly separable data.*

**Perceptron training rule:** for each training example (x, t) with target t ∈ {0, 1} and actual output o:

$$w_i\leftarrow w_i+\Delta w_i,\qquad \Delta w_i=\eta\,(t-o)\,x_i$$

- η = **learning rate** (small positive number, e.g., 0.1).
- If the output is correct (t = o), no change. If t = 1 but o = 0, weights **increase** on active inputs; if t = 0 but o = 1, they **decrease**.

**Algorithm:** initialise weights (zero or small random) → repeat over training examples: compute o, update weights by the rule → until all examples are classified correctly (or an epoch limit).

**Perceptron Convergence Theorem:** *If the training data is **linearly separable** and η is sufficiently small, the perceptron rule converges to a correct weight vector in a **finite number of updates**.* If the data is **not** linearly separable, it never converges (weights keep oscillating).

**Properties:** simple, online (one example at a time), guaranteed convergence only for separable data; the decision boundary is a hyperplane. (Worked example: Section 5, Example 2.)

---

### 2.4 Representational Limitations

**What a single perceptron can represent:** only **linearly separable** functions — those where a single line/hyperplane separates the 1s from the 0s. It can represent AND, OR, NOT, NAND, NOR. For 2 inputs, **14 of the 16** Boolean functions are linearly separable; the two exceptions are **XOR** and **XNOR**.

**The XOR problem:** XOR outputs 1 when the inputs differ. The points (0,1), (1,0) cannot be separated from (0,0), (1,1) by one straight line (diagram 4.5). Minsky and Papert's book *Perceptrons* (1969) highlighted this and other limits (e.g., parity, connectedness), which contributed to the first "AI winter" in neural-network research. (Algebraic proof: Section 3.4.)

**Overcoming the limitation:** use **multilayer networks** — hidden units compute intermediate features (e.g., OR and NAND), and the output unit combines them (XOR = OR AND NAND; Example 3). Other routes: non-linear feature transformation, or kernels (Unit 7).

**Further limitation:** a single layer cannot learn complex, non-linear decision regions, so more layers with non-linear activation are needed.

---

### 2.5 Gradient Descent Training

**Motivation:** the perceptron rule fails to converge for non-separable data. **Gradient descent (delta rule / Widrow–Hoff / LMS rule)** works on the **unthresholded linear output** $o=\mathbf{w}\cdot\mathbf{x}$ and finds the weights that minimise the squared error, even when the data are not separable.

**Error (cost) function** over training set D:

$$E(\mathbf{w})=\frac12\sum_{d\in D}(t_d-o_d)^2$$

E is a **bowl-shaped (convex) surface** over the weights for a linear unit, so gradient descent reaches the single global minimum.

**Gradient-descent rule:** move the weights in the direction of **steepest decrease** of E:

$$\Delta w_i=-\eta\frac{\partial E}{\partial w_i}=\eta\sum_{d\in D}(t_d-o_d)\,x_{id}$$

(derivation in Section 3.1).

**Two modes**

| Mode | Update | Remark |
|---|---|---|
| **Batch** (standard) GD | Sum the error over **all** examples, then update once | Stable, slower |
| **Incremental / Stochastic** GD (delta rule) | Update after **each** example: $\Delta w_i=\eta(t-o)x_i$ | Faster, can escape shallow minima, noisy path |

**Perceptron rule vs delta rule:** they look identical, but the perceptron rule uses the **thresholded** output (0/1) and converges in finitely many steps only for separable data, whereas the delta rule uses the **linear unthresholded** output and converges *asymptotically* toward the minimum error for any data if η is small (Table 7.2).

**Sigmoid unit (differentiable threshold):** to extend gradient descent to multiple layers, the step function is replaced by the smooth **sigmoid** $o=\sigma(net)=\frac{1}{1+e^{-net}}$ with $\sigma'(net)=o(1-o)$ (Unit 3). For one sigmoid unit: $\Delta w_i=\eta\,(t-o)\,o(1-o)\,x_i$.

---

### 2.6 Multilayer Networks

**Definition:** *A multilayer (feed-forward) network consists of an input layer, one or more hidden layers, and an output layer; signals flow only forward, from input to output, with no feedback.* Also called a **Multilayer Perceptron (MLP)**.

**Structure:** input units (just pass the attributes) → **hidden units** (weighted sum + non-linear activation) → **output units**. Layers are fully connected in the standard design.

**Why non-linear activation is essential:** if all units are linear, the network collapses to a single linear map: $W_2(W_1\mathbf{x})=(W_2W_1)\mathbf{x}$, no more powerful than one layer. Non-linearity (sigmoid, tanh, ReLU) lets hidden layers build complex functions.

**Common activation functions**

| Function | Formula | Range | Derivative |
|---|---|---|---|
| Step | 1 if z > 0 else 0 | {0, 1} | not differentiable |
| Sigmoid | $1/(1+e^{-z})$ | (0, 1) | $\sigma(1-\sigma)$ |
| Tanh | $\frac{e^z-e^{-z}}{e^z+e^{-z}}$ | (−1, 1) | $1-\tanh^2z$ |
| ReLU | $\max(0,z)$ | [0, ∞) | 0 or 1 |

**Expressive power (universal approximation):** every **Boolean function** can be represented by a network with one hidden layer; every **bounded continuous function** can be approximated to arbitrary accuracy by a network with **one hidden layer** (enough hidden units); **any function** can be approximated by a network with **two hidden layers**.

**Output coding:** regression → linear output unit; binary classification → one sigmoid unit; multi-class → one output unit per class (or softmax).

---

### 2.7 Backpropagation

**Definition:** *Backpropagation is the standard algorithm for training multilayer networks: it computes the error at the output, propagates it **backwards** layer by layer using the chain rule to find each weight's contribution to the error, and updates all weights by gradient descent.*

**Network assumed:** sigmoid units; error $E=\frac12\sum_{k\in outputs}(t_k-o_k)^2$.

**Algorithm (stochastic backpropagation) – for each training example:**

1. **Forward pass:** feed x through the network; compute the output of every hidden and output unit.
2. **Output-unit error term:** $\delta_k=o_k(1-o_k)(t_k-o_k)$
3. **Hidden-unit error term (error propagated back):** $\delta_j=h_j(1-h_j)\sum_{k}w_{kj}\delta_k$
4. **Update every weight:** $w_{ji}\leftarrow w_{ji}+\eta\,\delta_j\,x_{ji}$ ($x_{ji}$ = input from unit i to unit j).
5. Repeat over all examples (epochs) until the error is small or a stopping rule (validation error) is met.

**Remarks**
- **Local minima:** the error surface of a multilayer network may have local minima; gradient descent can get stuck, but in practice it often works well. Remedies: **momentum** ($\Delta w(n)=\eta\delta x+\mu\,\Delta w(n-1)$), several random restarts, stochastic updates.
- **Initialisation:** small random weights (symmetry must be broken; all-zero weights give identical hidden units).
- **Convergence:** training can be slow; the learning rate must be chosen carefully.
- **Complexity:** one backward pass costs about the same as a forward pass, i.e., O(number of weights) per example.
- **Vanishing gradient:** with sigmoid units the factor $o(1-o)\le0.25$ shrinks the error signal in deep networks (motivates ReLU).
- After training, only a forward pass is needed for prediction.

(Derivation: Section 3.2. Numerical example: Section 5, Example 5.)

---

### 2.8 Hidden Layers

**Role:** hidden layers sit between input and output and **transform the input into a new representation** in which the problem becomes easier (often linearly separable for the output layer). Each hidden unit acts as a **feature detector**: geometrically, one hidden unit with a threshold defines one hyperplane, so a layer of hidden units carves the input space into regions.

**Example (XOR):** the hidden units OR and NAND map the four inputs to the new points (0,1), (1,1), (1,1), (1,0). In this *hidden space*, class 1 = (1,1) and class 0 = {(0,1), (1,0)} **are linearly separable** — the output unit only needs the line $h_1+h_2=1.5$ (Example 3, diagram 4.6).

**Design issues**
- **Number of hidden layers:** one is enough for most tasks in theory; more layers (deep networks) learn hierarchical features (edges → shapes → objects).
- **Number of hidden units:** too few → **underfitting** (cannot represent the function); too many → **overfitting**, more computation. Chosen by experimentation / validation.
- **Number of weights** (with bias) for layer sizes $n_{in}\to n_h\to n_{out}$: $(n_{in}+1)n_h+(n_h+1)n_{out}$.

---

### 2.9 Intermediate and Distributed Representations

**Intermediate representations:** hidden units are not told what to compute; backpropagation **discovers useful intermediate features** by itself, which are neither the raw input nor the final output. In Mitchell's classic **8 × 3 × 8 identity network**, 8 one-hot inputs (10000000, 01000000, …) must be reproduced at the 8 outputs through only **3 hidden units**; training makes the hidden units develop a **compact, almost binary code** (like 000, 001, …, 111) for the 8 inputs — a new representation learned automatically (diagram 4.9).

**Distributed representation:** *a concept is represented by a **pattern of activity across many units**, and each unit takes part in representing many different concepts* — in contrast to a **local representation**, where one unit stands for one concept ("grandmother cell").

| Property | Benefit of distributed representation |
|---|---|
| Efficiency | n binary units can encode up to $2^n$ patterns (3 units → 8 codes) |
| Generalisation | Similar inputs get similar hidden patterns |
| Fault tolerance | Damage to one unit degrades performance gradually (graceful degradation) |
| Noise robustness | Pattern still recognisable if some units are noisy |

**Modern example:** word embeddings represent each word as a dense vector instead of a one-hot vector.

**Interpretation of hidden units** is often difficult; this is part of the "black-box" criticism of neural networks.

---

### 2.10 Overfitting

**Definition:** *A network overfits when it fits the training data (including noise) very closely but performs poorly on unseen data.* With enough hidden units and training time, an MLP can memorise the training set (see also Unit 4).

**Typical behaviour:** training error keeps falling with more epochs, but **validation error first falls and then rises** (diagram 4.10). Reasons: too many weights/hidden units for the amount of data; weights grow large and the decision surface becomes too complex; noise in data; too-long training.

**Remedies**

| Method | Idea |
|---|---|
| **Early stopping** | Monitor error on a separate **validation set**; stop training when it starts to rise and keep the best weights |
| **Weight decay (L2 regularisation)** | Add a penalty $\frac{\lambda}{2}\sum w^2$ to the error, which keeps weights small and the function smooth: $w\leftarrow(1-\eta\lambda)w-\eta\,\partial E/\partial w$ |
| **Fewer hidden units / layers** | Reduce the capacity of the network |
| **More (or augmented) training data** | Rotation, noise, etc.; reduces memorisation |
| **Cross-validation** | k-fold CV to choose the number of hidden units, epochs, λ |
| **Dropout** | Randomly switch off units during training to prevent co-adaptation |
| **Add noise / ensemble** | Averaging several networks (Unit 5) |

**Why early stopping works:** weights start small (network ≈ linear) and grow as training continues, so the function gradually becomes more complex; stopping early keeps it simple.

---

### 2.11 Learning Network Structure

Besides the weights, the **architecture** (number of hidden layers and units, connections) affects performance. Methods to choose it:

1. **Trial and cross-validation:** train several networks with different numbers of hidden units and select the best on validation data (simple, expensive).
2. **Constructive (growing) methods:** start with a small network and **add hidden units** when the error stops falling. *Cascade-Correlation* adds one hidden unit at a time, connects it to all inputs and earlier hidden units, trains it to correlate with the residual error, then **freezes** its weights.
3. **Destructive (pruning) methods:** start with a large network and **remove** unimportant weights or units. *Optimal Brain Damage* removes weights with the smallest *saliency* (effect on error, estimated from the second derivative); simple magnitude pruning removes very small weights; **weight decay** drives useless weights toward zero.
4. **Evolutionary methods:** a genetic algorithm searches over structures (and weights) — mentioned for completeness.

**Aim:** the smallest network that fits the data well (Occam's razor, Unit 4) — better generalisation, faster, easier to interpret.

---

### 2.12 Recurrent Networks

**Definition:** *A recurrent neural network (RNN) is a network with **feedback connections** (cycles): the output or hidden state at one time step is fed back as an input to the next step, giving the network a **memory** of past inputs.* Feed-forward networks have no memory and treat each input independently, so they are unsuitable for **sequences** (text, speech, time series).

**Basic RNN (Elman network):** at time t, with input $x_t$ and previous hidden state $h_{t-1}$:

$$h_t=\tanh(W_{xh}x_t+W_{hh}h_{t-1}+b_h),\qquad y_t=W_{hy}h_t+b_y$$

The **same weights are shared at every time step**. The network can be **unfolded in time** into a deep feed-forward network (diagram 4.11).

**Types:** Elman (feedback from hidden layer), Jordan (feedback from output layer), fully recurrent networks, and gated variants **LSTM** and **GRU**.

**Training – Backpropagation Through Time (BPTT):** unfold the network over T steps, apply ordinary backpropagation through the unfolded graph, and **sum** the weight gradients over all time steps.

**Problems:** **vanishing/exploding gradients** — the gradient through T steps contains a product of T factors; if they are < 1 it shrinks exponentially, if > 1 it explodes (e.g., $0.25^{10}\approx10^{-6}$; $1.1^{50}\approx117$), so plain RNNs forget long-term dependencies. **LSTM/GRU** use gates (input, forget, output) to control what is stored or discarded, solving this to a large extent.

**Applications:** language modelling and translation, speech recognition, handwriting recognition, time-series prediction, video analysis.

**Advantages:** handles variable-length sequences, shares weights, has memory. **Disadvantages:** harder and slower to train (sequential), gradient problems, limited long-term memory (plain RNN).

---

## 3. Mathematical Formulas and Derivations

### 3.1 Derivation of the gradient-descent (delta) rule for a linear unit

Unit: $o_d=\mathbf{w}\cdot\mathbf{x}_d$; error: $E(\mathbf{w})=\frac12\sum_d(t_d-o_d)^2$.

$$\frac{\partial E}{\partial w_i}=\frac12\sum_d2(t_d-o_d)\frac{\partial(t_d-o_d)}{\partial w_i}=\sum_d(t_d-o_d)\,(-x_{id})=-\sum_d(t_d-o_d)x_{id}$$

Because $\Delta w_i=-\eta\,\partial E/\partial w_i$:

$$\boxed{\Delta w_i=\eta\sum_{d\in D}(t_d-o_d)\,x_{id}}$$

Stochastic version (one example at a time): $\Delta w_i=\eta(t-o)x_i$. ∎

### 3.2 Derivation of the backpropagation rule

Notation: input $x_i$ → hidden unit j with $net_j=\sum_iw_{ji}x_i$, $h_j=\sigma(net_j)$ → output unit k with $net_k=\sum_jw_{kj}h_j$, $o_k=\sigma(net_k)$; $E=\frac12\sum_k(t_k-o_k)^2$. Useful fact: $\sigma'(net)=o(1-o)$ (Section 3.3).

Define the **error term** $\delta=-\partial E/\partial net$.

**Output unit k.** Weight $w_{kj}$ influences E only through $net_k$:

$$\frac{\partial E}{\partial w_{kj}}=\frac{\partial E}{\partial net_k}\,h_j,\qquad \frac{\partial E}{\partial net_k}=\frac{\partial E}{\partial o_k}\frac{\partial o_k}{\partial net_k}=-(t_k-o_k)\,o_k(1-o_k)$$

$$\Rightarrow\ \boxed{\delta_k=o_k(1-o_k)(t_k-o_k)},\qquad \Delta w_{kj}=\eta\,\delta_k\,h_j$$

**Hidden unit j.** $net_j$ influences E through **all** output units it feeds (chain rule, sum over k):

$$\frac{\partial E}{\partial net_j}=\sum_k\frac{\partial E}{\partial net_k}\frac{\partial net_k}{\partial net_j}=\sum_k(-\delta_k)\,w_{kj}\,\frac{\partial h_j}{\partial net_j}=-h_j(1-h_j)\sum_kw_{kj}\delta_k$$

$$\Rightarrow\ \boxed{\delta_j=h_j(1-h_j)\sum_kw_{kj}\delta_k},\qquad \Delta w_{ji}=\eta\,\delta_j\,x_i\ \ ∎$$

**Interpretation:** each hidden unit's error is the weighted sum of the errors of the units it feeds, scaled by its own slope $h(1-h)$ — the error is **propagated backwards**. For deeper networks the same formula is applied layer by layer.

### 3.3 Derivative of the sigmoid

$\sigma(z)=(1+e^{-z})^{-1}$. $\sigma'(z)=\dfrac{e^{-z}}{(1+e^{-z})^2}=\dfrac{1}{1+e^{-z}}\cdot\dfrac{e^{-z}}{1+e^{-z}}=\sigma(z)\,[1-\sigma(z)]$. Its maximum value is **0.25** (at z = 0). ∎

### 3.4 Proof that a single perceptron cannot represent XOR

Suppose weights $w_1,w_2$ and bias b exist with output 1 when $net>0$. XOR requires:

1. (0,0) → 0: $b\le0$
2. (0,1) → 1: $w_2+b>0$
3. (1,0) → 1: $w_1+b>0$
4. (1,1) → 0: $w_1+w_2+b\le0$

Add (2) and (3): $w_1+w_2+2b>0\Rightarrow w_1+w_2+b>-b$. From (1), $-b\ge0$, so $w_1+w_2+b>0$, which **contradicts (4)**. Hence no such weights exist. ∎

### 3.5 Weight decay

With penalised error $J=E+\frac{\lambda}{2}\sum w^2$: $\partial J/\partial w=\partial E/\partial w+\lambda w$, so

$$w\leftarrow w-\eta\Big(\frac{\partial E}{\partial w}+\lambda w\Big)=(1-\eta\lambda)\,w-\eta\frac{\partial E}{\partial w}$$

Each step first *shrinks* the weight by the factor $(1-\eta\lambda)$ ("decay"). ∎

### 3.6 Key formulas summary

| Formula | Purpose |
|---|---|
| $o=1$ if $\mathbf{w}\cdot\mathbf{x}>0$ else 0 | Linear threshold unit / perceptron |
| $\Delta w_i=\eta(t-o)x_i$ | Perceptron rule and delta rule (stochastic) |
| $E=\frac12\sum(t-o)^2$ | Squared-error cost |
| $\Delta w_i=\eta\sum_d(t_d-o_d)x_{id}$ | Batch gradient descent |
| $\sigma(z)=1/(1+e^{-z})$; $\sigma'=\sigma(1-\sigma)$ | Sigmoid and derivative |
| $\delta_k=o_k(1-o_k)(t_k-o_k)$ | Output-unit error term |
| $\delta_j=h_j(1-h_j)\sum_kw_{kj}\delta_k$ | Hidden-unit error term |
| $\Delta w_{ji}=\eta\,\delta_j\,x_{ji}$ | Backprop weight update |
| $\Delta w(n)=\eta\delta x+\mu\Delta w(n-1)$ | Momentum |
| $w\leftarrow(1-\eta\lambda)w-\eta\,\partial E/\partial w$ | Weight decay |
| $(n_{in}+1)n_h+(n_h+1)n_{out}$ | Number of parameters (1 hidden layer) |
| $h_t=\tanh(W_{xh}x_t+W_{hh}h_{t-1}+b)$ | Recurrent unit |

---

## 4. Diagrams and Visual Representations

### 4.1 Biological neuron

```
   Dendrites (inputs)
      \  \  |  /
       \  \ | /
        [ Cell body (soma) ]---------- Axon ----------> Synapses -> next neuron
        (sums inputs; fires if                         (connection strength
         total > threshold)                             = weight)
```

### 4.2 Artificial neuron (LTU / perceptron)

```
   x1 --w1--\
   x2 --w2---\
   .          (  SUM  ) --> net = w0 + w1x1 + ... + wnxn --> [ Activation ] --> o
   xn --wn---/                                              (step / sigmoid)
   1  --w0--/   (bias input x0 = 1)
```

### 4.3 LTU decision boundary (2 inputs)

```
  x2 |
     |  o      /           w1*x1 + w2*x2 + w0 = 0   (decision line)
     |    o  /      +
     |     /    +   +      side with net > 0  ->  output 1  (+)
     |   / +                side with net < 0  ->  output 0  (o)
     +----------------- x1
```

### 4.4 Perceptron learning flowchart

```mermaid
flowchart TD
    A[Initialise weights to 0 or small random values] --> B[Take next training example x with target t]
    B --> C[Compute o = 1 if w.x > 0 else 0]
    C --> D{o equal to t?}
    D -- Yes --> E[No change]
    D -- No --> F[Update w_i = w_i + eta * t minus o * x_i]
    E --> G{All examples correct in a full pass?}
    F --> G
    G -- No --> B
    G -- Yes --> H[Stop - weights found]
```

### 4.5 XOR is not linearly separable

```
  x2
  1 |  (0,1)=1 ●          ○ (1,1)=0          ● = output 1
    |                                         ○ = output 0
  0 |  (0,0)=0 ○          ● (1,0)=1
    +------------------------------ x1       No single straight line can put
         0                  1                both ● on one side and both ○ on the other.
```

### 4.6 Solving XOR with a hidden layer

```
                  hidden units            output unit
   x1 ---(+1)---> [ h1 = OR   ] ---(+1)--\
      \   (-1)       bias -0.5            [ AND ] --> XOR
       \ /                                 bias -1.5
        X          [ h2 = NAND ] ---(+1)--/
       / \   (-1)      bias +1.5
   x2 ---(+1)--->
   (h1: weights (1,1); h2: weights (-1,-1))

   Hidden space (h1,h2):  (0,0)->(0,1)   (0,1)->(1,1)   (1,0)->(1,1)   (1,1)->(1,0)
   Class 1 = (1,1);  class 0 = (0,1),(1,0)  -> separable by h1 + h2 = 1.5
```

### 4.7 Multilayer (feed-forward) network

```
  Input layer        Hidden layer        Output layer
     (x1) o ---------> o ---------\
            \  \     /               >--> o  (o1)
     (x2) o --\--\--> o ---------/   /
            \  /  \  \             /
     (x3) o ---X---> o ---------> o   (o2)
   (every unit connects to all units in the next layer; signals flow forward only)
```

### 4.8 Backpropagation – forward and backward passes

```mermaid
flowchart LR
    X[Input x] -->|forward| H[Hidden h = sigma of W1 x]
    H -->|forward| O[Output o = sigma of W2 h]
    O --> E[Error E = 1/2 sum t minus o squared]
    E -->|delta_k = o 1-o t-o| D2[Output deltas]
    D2 -->|delta_j = h 1-h sum w delta| D1[Hidden deltas]
    D1 --> U[Update all weights: w = w + eta * delta * input]
```

### 4.9 Intermediate (distributed) representation – 8 × 3 × 8 network

```
 Input (one-hot)      Hidden (3 units = learned code)      Output (same one-hot)
   10000000   ----->        0 0 0                ----->        10000000
   01000000   ----->        0 0 1                ----->        01000000
   00100000   ----->        0 1 0                ----->        00100000
      ...                    ...                                 ...
   00000001   ----->        1 1 1                ----->        00000001
 (8 patterns squeezed through only 3 hidden units: a compact, distributed binary-like code)
```

### 4.10 Overfitting and early stopping

```
 Error
   |\
   | \                 validation error (rises again)
   |  \         ...........
   |   \  ...''''
   |    \'
   |     \_____________  training error (keeps falling)
   |      \_____________
   +------------------------------ Training epochs
              ^
        stop here (early stopping)
```

### 4.11 Recurrent network and its unfolding in time

```
   Folded:                        Unfolded over three time steps:

        +--+                      x1       x2       x3
   x -->|  |--> y                  |        |        |
        |h |                       v        v        v
        +--+                  h0->[h1]---->[h2]---->[h3]
         ^  |                      |        |        |
         |__|  (feedback)          v        v        v
                                   y1       y2       y3
   (same weights W used at every time step; hidden state carries memory)
```

---

## 5. Solved Examples

### Example 1 – Logic gates with linear threshold units

**Problem:** Verify the AND gate with $w=(1,1)$, $w_0=-1.5$ (output 1 if net > 0), and show that NAND needs weights (−1, −1) and bias 1.5.

**Solution (AND):**

| x₁ | x₂ | net = x₁ + x₂ − 1.5 | Output |
|---|---|---|---|
| 0 | 0 | −1.5 | 0 |
| 0 | 1 | −0.5 | 0 |
| 1 | 0 | −0.5 | 0 |
| 1 | 1 | +0.5 | 1 |

**NAND:** net = −x₁ − x₂ + 1.5 → (0,0): 1.5 → 1; (0,1): 0.5 → 1; (1,0): 0.5 → 1; (1,1): −0.5 → 0 ✔.

### Example 2 – Perceptron learning of the OR function (full dry run)

**Setup:** weights $(w_0,w_1,w_2)=(0,0,0)$, η = 1, output 1 if net > 0; examples (0,0)→0, (0,1)→1, (1,0)→1, (1,1)→1. Input vector includes $x_0=1$.

| Epoch | Example (x₁,x₂) | t | net | o | Action | New $(w_0,w_1,w_2)$ |
|---|---|---|---|---|---|---|
| 1 | (0,0) | 0 | 0 | 0 | correct | (0,0,0) |
| 1 | (0,1) | 1 | 0 | 0 | **t−o = +1**, add (1,0,1) | **(1,0,1)** |
| 1 | (1,0) | 1 | 1 | 1 | correct | (1,0,1) |
| 1 | (1,1) | 1 | 2 | 1 | correct | (1,0,1) |
| 2 | (0,0) | 0 | 1 | 1 | **t−o = −1**, subtract (1,0,0) | **(0,0,1)** |
| 2 | (0,1) | 1 | 1 | 1 | correct | (0,0,1) |
| 2 | (1,0) | 1 | 0 | 0 | **+1**, add (1,1,0) | **(1,1,1)** |
| 2 | (1,1) | 1 | 3 | 1 | correct | (1,1,1) |
| 3 | (0,0) | 0 | 1 | 1 | **−1**, subtract (1,0,0) | **(0,1,1)** |
| 3 | (0,1),(1,0),(1,1) | 1,1,1 | 1,1,2 | 1,1,1 | all correct | (0,1,1) |
| 4 | all four | | | | all correct → **converged** | **(0,1,1)** |

**Result:** $o=1$ if $x_1+x_2>0$, i.e., the **OR** function. The same procedure on AND (initial weights 0, η = 1) converges to $(w_0,w_1,w_2)=(-2,2,1)$ after 5 epochs of updates (a valid AND: only (1,1) gives net = 1 > 0).

### Example 3 – Solving XOR with a two-layer network

**Network:** $h_1=\text{OR}$: weights (1,1), bias −0.5; $h_2=\text{NAND}$: weights (−1,−1), bias 1.5; output = AND of $h_1,h_2$: weights (1,1), bias −1.5 (all step units).

| x₁ | x₂ | h₁ (OR) | h₂ (NAND) | Output net = h₁ + h₂ − 1.5 | Output | XOR |
|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 1 | −0.5 | 0 | 0 ✔ |
| 0 | 1 | 1 | 1 | 0.5 | 1 | 1 ✔ |
| 1 | 0 | 1 | 1 | 0.5 | 1 | 1 ✔ |
| 1 | 1 | 1 | 0 | −0.5 | 0 | 0 ✔ |

The hidden layer converts the non-separable problem into a separable one (diagram 4.6).

### Example 4 – One step of the delta rule (gradient descent on a linear unit)

**Problem:** $\mathbf{w}=(0.2,0.1)$, $\mathbf{x}=(1,2)$, t = 1, η = 0.1. Apply one update.

**Solution:**
- $o=0.2(1)+0.1(2)=0.4$; error $t-o=0.6$
- $\Delta w_1=0.1(0.6)(1)=0.06$; $\Delta w_2=0.1(0.6)(2)=0.12$
- New $\mathbf{w}=(0.26,0.22)$; new output $=0.26+0.44=\mathbf{0.70}$ → error reduced from 0.6 to 0.3 ✔.

### Example 5 – One step of backpropagation (numerical)

**Network:** 2 inputs → 2 hidden sigmoid units → 1 sigmoid output; biases ignored for simplicity. Input $\mathbf{x}=(1,0)$, target t = 1, η = 0.5.

Weights: input→hidden: $w_{h1}=(0.4,\,0.1)$, $w_{h2}=(-0.2,\,0.3)$; hidden→output: $v=(0.3,\,0.5)$.

**Forward pass**
- $net_{h1}=0.4(1)+0.1(0)=0.4\Rightarrow h_1=\sigma(0.4)=0.5987$
- $net_{h2}=-0.2\Rightarrow h_2=\sigma(-0.2)=0.4502$
- $net_o=0.3(0.5987)+0.5(0.4502)=0.4047\Rightarrow o=\sigma(0.4047)=0.5998$
- Error $E=\frac12(1-0.5998)^2=\mathbf{0.0801}$

**Backward pass (error terms)**
- Output: $\delta_o=o(1-o)(t-o)=0.5998\times0.4002\times0.4002=\mathbf{0.0961}$
- Hidden 1: $\delta_{h1}=h_1(1-h_1)\,v_1\,\delta_o=0.2403\times0.3\times0.0961=\mathbf{0.00692}$
- Hidden 2: $\delta_{h2}=h_2(1-h_2)\,v_2\,\delta_o=0.2475\times0.5\times0.0961=\mathbf{0.01189}$

**Weight updates ($\Delta w=\eta\,\delta\,\text{input}$)**
- $v_1=0.3+0.5(0.0961)(0.5987)=\mathbf{0.3288}$; $v_2=0.5+0.5(0.0961)(0.4502)=\mathbf{0.5216}$
- $w_{h1,x_1}=0.4+0.5(0.00692)(1)=\mathbf{0.4035}$; $w_{h2,x_1}=-0.2+0.5(0.01189)(1)=\mathbf{-0.1941}$
- Weights from $x_2$ do not change (because $x_2=0$).

**Check (new forward pass):** $h_1=0.5995$, $h_2=0.4516$, $o=\sigma(0.4327)=\mathbf{0.6065}$, $E=\mathbf{0.0774}$ — the output moved toward the target 1 and the error decreased (0.0801 → 0.0774) ✔.

### Example 6 – Parameter count and the effect of weight decay

- A 4–5–3 network has $(4+1)\cdot5+(5+1)\cdot3=25+18=\mathbf{43}$ weights (including biases).
- Weight decay with η = 0.1, λ = 0.01 and zero error gradient: $w=2\to(1-0.001)\times2=\mathbf{1.998}$ (a small shrink at every step).

### Example 7 – Forward pass of a simple recurrent unit

**Problem:** $W_{xh}=0.5$, $W_{hh}=0.8$, no bias, $h_0=0$, inputs $x=(1,\,0.5,\,-1)$. Find $h_1,h_2,h_3$.

**Solution:**
- $h_1=\tanh(0.5\cdot1+0.8\cdot0)=\tanh(0.5)=\mathbf{0.462}$
- $h_2=\tanh(0.5\cdot0.5+0.8\cdot0.462)=\tanh(0.620)=\mathbf{0.551}$
- $h_3=\tanh(0.5\cdot(-1)+0.8\cdot0.551)=\tanh(-0.059)=\mathbf{-0.059}$

Each state depends on all earlier inputs — the network has memory.

---

## 6. Algorithms and Python Implementation

### 6.1 Perceptron training (pseudocode)

```
Initialise w (including bias w0) to 0 or small random values
repeat (one epoch)
    errors <- 0
    for each training example (x, t):
        o <- 1 if w . x > 0 else 0
        if o != t:
            w <- w + eta * (t - o) * x        (x includes x0 = 1)
            errors <- errors + 1
until errors = 0 (or maximum epochs reached)
```

**Dry run:** Example 2. **Complexity:** O(n) per example, n = number of inputs.

### 6.2 Backpropagation – stochastic algorithm (pseudocode)

```
Initialise all weights to small random numbers
repeat until stopping criterion (small error or validation error rising):
    for each training example (x, t):
        1. Forward: compute output o_u of every unit u
        2. For each output unit k:  delta_k <- o_k (1 - o_k) (t_k - o_k)
        3. For each hidden unit j:  delta_j <- h_j (1 - h_j) * sum_k ( w_kj * delta_k )
        4. For every weight w_ji:   w_ji   <- w_ji + eta * delta_j * x_ji
```

**Dry run:** Example 5. **Complexity:** O(W) per example (W = number of weights); one epoch = O(m·W).

### 6.3 Python – perceptron learning OR

```python
import numpy as np

X = np.array([[0,0],[0,1],[1,0],[1,1]])
t = np.array([0,1,1,1])                 # OR function
w = np.zeros(2);  b = 0.0;  eta = 1

for epoch in range(20):
    errors = 0
    for x, target in zip(X, t):
        o = 1 if w @ x + b > 0 else 0
        if o != target:
            w += eta * (target - o) * x
            b += eta * (target - o)
            errors += 1
    if errors == 0:
        break
print(w, b)          # [1. 1.] 0.0
```

### 6.4 Python – backpropagation from scratch (learning XOR)

```python
import numpy as np
sig = lambda z: 1 / (1 + np.exp(-z))

X = np.array([[0,0],[0,1],[1,0],[1,1]], float)
T = np.array([[0],[1],[1],[0]], float)           # XOR targets

np.random.seed(1)
W1 = np.random.randn(2, 4); b1 = np.zeros(4)     # 2 inputs -> 4 hidden
W2 = np.random.randn(4, 1); b2 = np.zeros(1)     # 4 hidden -> 1 output
lr = 0.5

for epoch in range(10000):
    H = sig(X @ W1 + b1)                          # forward pass
    O = sig(H @ W2 + b2)
    dO = (O - T) * O * (1 - O)                    # output delta (sign: gradient of E)
    dH = (dO @ W2.T) * H * (1 - H)                # hidden delta (propagated back)
    W2 -= lr * H.T @ dO;  b2 -= lr * dO.sum(0)    # weight updates
    W1 -= lr * X.T @ dH;  b1 -= lr * dH.sum(0)

print(np.round(O.ravel(), 3))                     # close to [0, 1, 1, 0]
```

*(With this seed the printed outputs are approximately 0.008, 0.986, 0.984, 0.021. Here `dO` is $-\delta_k$, so the updates use "−=".)*

### 6.5 Python – MLP with early stopping and weight decay (scikit-learn)

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
sc = StandardScaler().fit(X_tr);  X_tr, X_te = sc.transform(X_tr), sc.transform(X_te)

mlp = MLPClassifier(hidden_layer_sizes=(10,), activation="logistic",
                    alpha=1e-3,              # L2 weight decay
                    early_stopping=True,     # stop when validation score stops improving
                    max_iter=2000, random_state=0).fit(X_tr, y_tr)
print("Test accuracy:", mlp.score(X_te, y_te))
```

### 6.6 Python – forward pass of a simple RNN

```python
import numpy as np
Wxh, Whh = 0.5, 0.8
h = 0.0
for xt in [1, 0.5, -1]:
    h = np.tanh(Wxh * xt + Whh * h)
    print(round(h, 3))          # 0.462, 0.551, -0.059
```

---

## 7. Comparison Tables

### 7.1 Biological neuron vs Artificial neuron

| Basis | Biological | Artificial |
|---|---|---|
| Inputs | Dendrites | Input values $x_i$ |
| Connection strength | Synaptic strength | Weights $w_i$ |
| Processing | Soma sums and fires above threshold | Weighted sum + activation function |
| Output | Axon | Output value o |
| Speed | Slow (~ms) but massively parallel | Fast (ns), usually sequential |
| Learning | Changing synapses | Changing weights |

### 7.2 Perceptron rule vs Delta rule (gradient descent)

| Basis | Perceptron rule | Delta rule |
|---|---|---|
| Output used | Thresholded (0/1) | Linear unthresholded ($\mathbf{w}\cdot\mathbf{x}$) |
| Update | $\eta(t-o)x_i$ | $\eta(t-o)x_i$ |
| Convergence | **Finite steps if linearly separable** | Asymptotic to minimum error; works for non-separable data |
| Based on | Error correction | Gradient descent on $E=\frac12\sum(t-o)^2$ |
| Non-separable data | Does not converge | Converges (to best squared-error fit) |

### 7.3 Single-layer perceptron vs Multilayer perceptron

| Basis | Perceptron | MLP |
|---|---|---|
| Layers | Input and output only | At least one hidden layer |
| Activation | Step | Sigmoid / tanh / ReLU |
| Decision boundary | Linear | Non-linear |
| XOR | Cannot | Can |
| Training | Perceptron / delta rule | Backpropagation |
| Power | Linearly separable functions | Universal approximator |

### 7.4 Batch vs Stochastic gradient descent

| Basis | Batch | Stochastic (incremental) |
|---|---|---|
| Update after | All examples | Each example |
| Speed per update | Slow | Fast |
| Path | Smooth | Noisy |
| Local minima | More likely to get stuck | Can escape shallow minima |

### 7.5 Feed-forward vs Recurrent networks

| Basis | Feed-forward | Recurrent |
|---|---|---|
| Connections | One-way, no cycles | Feedback cycles |
| Memory | None | Hidden state remembers the past |
| Input | Fixed-size, independent | Sequences of variable length |
| Training | Backpropagation | Backpropagation through time |
| Problems | Overfitting | Overfitting + vanishing/exploding gradients |
| Uses | Classification, regression | Text, speech, time series |

### 7.6 Local vs Distributed representation

| Basis | Local | Distributed |
|---|---|---|
| Concept stored in | One unit | Pattern over many units |
| Units needed for $2^n$ concepts | $2^n$ | n |
| Fault tolerance | Poor | Graceful degradation |
| Generalisation | Poor | Good (similar patterns) |

### 7.7 Overfitting remedies

| Remedy | Effect |
|---|---|
| Early stopping | Stops before noise is memorised |
| Weight decay | Small weights → smoother function |
| Fewer hidden units | Lower capacity |
| More data / augmentation | Less memorisation |
| Dropout | Reduces co-adaptation of units |

---

## 8. Exam Questions and Answers

### 2-Mark Questions

**Q1. What is an artificial neural network?**
A computing model made of many simple interconnected processing units (neurons) whose connection weights are adjusted from data to learn input–output mappings; inspired by the biological brain.

**Q2. What is a linear threshold unit?**
A unit that computes the weighted sum of its inputs and outputs 1 if the sum (including bias) exceeds zero, otherwise 0: $o=1$ if $\mathbf{w}\cdot\mathbf{x}>0$.

**Q3. State the perceptron training rule.**
$w_i\leftarrow w_i+\eta(t-o)x_i$, where t = target, o = actual output, η = learning rate.

**Q4. What is meant by linearly separable?**
Classes that can be separated perfectly by a single straight line/hyperplane. A perceptron can learn only such problems.

**Q5. Why can a perceptron not represent XOR?**
XOR is not linearly separable; no single line can separate (0,1), (1,0) from (0,0), (1,1).

**Q6. What is the delta rule?**
The gradient-descent rule $\Delta w_i=\eta(t-o)x_i$ that minimises the squared error $E=\frac12\sum(t-o)^2$ of a linear unit.

**Q7. Why are non-linear activation functions needed in multilayer networks?**
Without them the whole network reduces to one linear transformation, so hidden layers would add no power.

**Q8. What is backpropagation?**
An algorithm that trains multilayer networks by propagating the output error backwards through the layers with the chain rule and updating weights by gradient descent.

**Q9. What is the role of a hidden layer?**
It transforms the inputs into an intermediate feature representation that makes the problem easier (often linearly separable) for the output layer.

**Q10. What is a distributed representation?**
A concept is represented by a pattern of activity over many units, and each unit participates in many concepts.

**Q11. What is early stopping?**
Stopping training when the error on a validation set begins to rise, to prevent overfitting.

**Q12. What is a recurrent neural network?**
A network with feedback connections so that previous hidden states influence the current output; used for sequential data.

---

### 5-Mark Questions

**Q1. Explain the biological motivation for artificial neural networks and compare a biological neuron with an artificial neuron.**
*Answer:* Draw diagram 4.1 → describe dendrites, soma, axon, synapse → give the brain figures (≈ 10¹¹ neurons, ≈ 10⁴ connections each, ≈ 10⁻³ s switching) and the "massive parallelism" argument → table 7.1 → artificial neuron diagram 4.2.

**Q2. Explain the perceptron and its training rule. State the convergence theorem.**
*Answer:* Definition and LTU formula (2.2, 2.3) → rule $\Delta w_i=\eta(t-o)x_i$ with meaning for t > o and t < o → flowchart 4.4 → convergence theorem (finite steps if linearly separable) → short dry run (Example 2).

**Q3. What are the representational limitations of a perceptron? How can they be overcome?**
*Answer:* Only linearly separable functions (14 of 16 two-input Boolean functions) → XOR diagram 4.5 → algebraic proof (3.4) → solution with a hidden layer (diagram 4.6, Example 3) → Minsky & Papert.

**Q4. Derive the gradient-descent (delta) rule. Differentiate batch and stochastic gradient descent.**
*Answer:* Error function → derivation in 3.1 → boxed rule → Table 7.4 → difference from the perceptron rule (Table 7.2).

**Q5. Explain multilayer networks, hidden layers and why non-linearity is required.**
*Answer:* Layers and forward flow (diagram 4.7) → activation-function table → $W_2W_1$ collapse argument → role of hidden units as feature detectors (XOR in hidden space) → universal approximation facts.

**Q6. What is overfitting in neural networks? Explain methods to avoid it.**
*Answer:* Definition and causes → error-vs-epochs graph 4.10 → early stopping, weight decay (formula $(1-\eta\lambda)w$), fewer hidden units, more data/augmentation, cross-validation, dropout (Table 7.7).

**Q7. Explain how the structure of a neural network can be learned.**
*Answer:* Cross-validation over the number of hidden units → constructive methods (cascade-correlation) → destructive methods (pruning, Optimal Brain Damage, weight decay) → aim: smallest network that fits well (Occam's razor).

**Q8. Explain intermediate and distributed representations with an example.**
*Answer:* Hidden units discover features by themselves → 8 × 3 × 8 identity network (diagram 4.9) → definition of distributed vs local representation → benefits (efficiency 2ⁿ codes, generalisation, fault tolerance) (Table 7.6).

---

### 10-Mark Questions

**Q1. Explain the backpropagation algorithm for multilayer networks. Derive the weight-update rules and solve a numerical example.**

*Answer outline:*
1. **Introduction:** multilayer network, sigmoid units, error $E=\frac12\sum(t-o)^2$ (diagram 4.7).
2. **Algorithm:** forward pass, output deltas, hidden deltas, weight update (Section 2.7 / 6.2) and flowchart 4.8.
3. **Derivation:** chain rule for output unit $\delta_k=o_k(1-o_k)(t_k-o_k)$ and hidden unit $\delta_j=h_j(1-h_j)\sum w_{kj}\delta_k$ (Section 3.2), including $\sigma'=\sigma(1-\sigma)$ (3.3).
4. **Numerical example:** Example 5 (o = 0.5998 → 0.6065; E = 0.0801 → 0.0774).
5. **Remarks:** local minima, momentum, learning rate, vanishing gradient, complexity O(W).

**Q2. Explain the perceptron, its learning algorithm and representational limitations. Show how a multilayer network solves the XOR problem.**

*Answer outline:*
1. LTU and perceptron model (2.2, 2.3, diagram 4.2); LTU gates table.
2. Training rule, flowchart 4.4, dry run on OR (Example 2), convergence theorem.
3. **Limitations:** linear separability, XOR diagram 4.5, algebraic proof (3.4).
4. **Solution:** hidden layer with OR and NAND, output AND (Example 3, diagram 4.6); hidden-space separability.
5. Perceptron vs MLP table 7.3.

**Q3. What is overfitting in neural networks? Explain the techniques used to prevent it and the methods for learning the network structure.**

*Answer outline:*
1. Overfitting: definition, causes, graph 4.10.
2. Remedies: early stopping, weight decay with derivation (3.5), fewer units, more data, dropout, cross-validation (Table 7.7).
3. **Learning structure:** cross-validation, constructive (cascade-correlation), destructive (Optimal Brain Damage, pruning), evolutionary (2.11).
4. Conclusion: prefer the smallest network that generalises well; link to Occam's razor and pruning in decision trees.

**Q4. Explain recurrent neural networks. How are they trained? What are their problems and how are they overcome?**

*Answer outline:*
1. Need for memory in sequence problems; feed-forward vs recurrent (Table 7.5).
2. **Model:** $h_t=\tanh(W_{xh}x_t+W_{hh}h_{t-1}+b)$, $y_t=W_{hy}h_t+b_y$; diagram 4.11 (folded and unfolded); Elman/Jordan types.
3. **Training:** backpropagation through time (unfold, backprop, sum gradients).
4. **Numerical:** Example 7 (h = 0.462, 0.551, −0.059).
5. **Problems:** vanishing/exploding gradients ($0.25^{10}\approx10^{-6}$); **LSTM/GRU** gating as the solution.
6. Applications.

---

### Numerical Questions

**N1.** Design an LTU for the NOT gate and verify it.

*Solution:* weight $w_1=-1$, bias $w_0=0.5$: x = 0 → net = 0.5 → **1**; x = 1 → net = −0.5 → **0** ✔.

**N2.** A perceptron has $w=(0.2,-0.1)$, bias 0.1, η = 0.1 and output 1 if net > 0. For input (1,1) with target 0, perform one update.

*Solution:* net = 0.2 − 0.1 + 0.1 = 0.2 > 0 → o = 1, t = 0, so t − o = −1. $\Delta w=0.1(-1)(1,1)=(-0.1,-0.1)$, $\Delta b=-0.1$. New $w=(0.1,-0.2)$, b = 0. Check: net = 0.1 − 0.2 + 0 = −0.1 → o = **0** ✔.

**N3.** For a linear unit with $w=(0.2,0.1)$, x = (1, 2), t = 1, η = 0.1, apply one delta-rule update.

*Solution:* o = 0.4, error 0.6; $\Delta w=(0.06,0.12)$; new $w=(0.26,0.22)$; new o = **0.70**.

**N4.** Compute σ′ at net = 0 and at net = 2.

*Solution:* net = 0: o = 0.5, σ′ = 0.5(0.5) = **0.25** (maximum). net = 2: o = 0.8808, σ′ = 0.8808 × 0.1192 = **0.105**.

**N5.** An output sigmoid unit has o = 0.8, target t = 1. Find δ and, for a hidden output h = 0.5 and η = 0.5, the weight change.

*Solution:* $\delta=o(1-o)(t-o)=0.8(0.2)(0.2)=\mathbf{0.032}$; $\Delta w=\eta\delta h=0.5(0.032)(0.5)=\mathbf{0.008}$.

**N6.** A hidden unit has h = 0.6 and feeds one output unit through weight 0.4; the output delta is 0.05. Find the hidden delta.

*Solution:* $\delta_h=h(1-h)\,w\,\delta_o=0.24\times0.4\times0.05=\mathbf{0.0048}$.

**N7.** Count the weights (with biases) in a 10–20–20–1 network.

*Solution:* $(10+1)\cdot20+(20+1)\cdot20+(20+1)\cdot1=220+420+21=\mathbf{661}$.

**N8.** With η = 0.1, λ = 0.01 and a current weight w = 2, find the weight after one weight-decay step if the error gradient is zero.

*Solution:* $w=(1-0.1\times0.01)\times2=0.999\times2=\mathbf{1.998}$.

---

## 9. Unit Revision

### Important definitions

- **ANN:** network of weighted, interconnected simple units that learns from data.
- **LTU / perceptron:** weighted sum + threshold; perceptron = trainable LTU.
- **Linearly separable:** separable by a hyperplane.
- **Gradient descent:** move weights along $-\partial E/\partial w$.
- **Backpropagation:** chain-rule gradient descent for multilayer networks.
- **Distributed representation:** concepts as patterns over many units.
- **Overfitting:** low training error, high test error.
- **RNN:** network with feedback; hidden state = memory.

### Important formulas

- $o=1$ if $\mathbf{w}\cdot\mathbf{x}>0$; $\Delta w_i=\eta(t-o)x_i$
- $E=\frac12\sum(t-o)^2$; $\Delta w_i=\eta\sum(t-o)x_i$
- $\sigma(z)=\frac{1}{1+e^{-z}}$, $\sigma'=\sigma(1-\sigma)\le0.25$
- $\delta_k=o_k(1-o_k)(t_k-o_k)$; $\delta_j=h_j(1-h_j)\sum w_{kj}\delta_k$; $\Delta w_{ji}=\eta\delta_jx_{ji}$
- Weight decay: $w\leftarrow(1-\eta\lambda)w-\eta\,\partial E/\partial w$
- RNN: $h_t=\tanh(W_{xh}x_t+W_{hh}h_{t-1}+b)$

### Important diagrams

Biological neuron; artificial neuron; XOR plot; XOR network (OR, NAND, AND); multilayer network; backprop flowchart; 8 × 3 × 8 encoder; overfitting/early-stopping curve; unfolded RNN.

### Important algorithms

Perceptron training; delta rule (batch/stochastic); backpropagation; BPTT; early stopping; cascade-correlation / pruning.

### Quick revision points

- Perceptron converges **only if** data are linearly separable; XOR needs a hidden layer.
- Perceptron rule = thresholded output; delta rule = linear output, works on non-separable data.
- Without non-linearity, many layers = one linear layer.
- Backprop = forward pass, output δ, hidden δ (weighted sum of next-layer δ), update.
- Initialise weights small and random (never all equal).
- Too many hidden units → overfit; too few → underfit.
- Early stopping + weight decay are the standard cures for overfitting.
- RNN = weight sharing across time; vanishing gradient → LSTM/GRU.

### Common mistakes to avoid

- Forgetting the **bias/threshold** weight.
- Using the sigmoid derivative incorrectly (it is $o(1-o)$, not $1-o$).
- Updating weights before computing **all** deltas of the layer (compute deltas with the old weights).
- Forgetting the sign: $\Delta w=\eta\delta x$ with $\delta=(t-o)\cdots$ (add), versus subtracting $\eta\,\partial E/\partial w$.
- Initialising all weights to 0 in a multilayer network.
- Claiming a perceptron can learn XOR, or that backpropagation guarantees the global minimum.
- Confusing distributed with local representation, or recurrent with feed-forward networks.

---

## 10. Final Syllabus Checklist

| # | Syllabus Topic | Covered |
|---|---|---|
| 1 | Neurons and Biological Motivation | ✅ (2.1) |
| 2 | Linear Threshold Units | ✅ (2.2) |
| 3 | Perceptrons | ✅ (2.3) |
| 4 | Representational Limitations | ✅ (2.4) |
| 5 | Gradient Descent Training | ✅ (2.5) |
| 6 | Multilayer Networks | ✅ (2.6) |
| 7 | Backpropagation | ✅ (2.7) |
| 8 | Hidden Layers | ✅ (2.8) |
| 9 | Intermediate and Distributed Representations | ✅ (2.9) |
| 10 | Overfitting | ✅ (2.10) |
| 11 | Learning Network Structure | ✅ (2.11) |
| 12 | Recurrent Networks | ✅ (2.12) |

**All topics of Unit 6 are covered.**
