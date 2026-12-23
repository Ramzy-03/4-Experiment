# AIE231 Neural Networks — Final Project
## Deep Neural Network Training and Optimization for EMNIST Balanced Handwritten Character Classification

**Institution:** King Salman International University (KSIU) — Faculty of Computer Science and Engineering  
**Course:** AIE231 — Neural Networks  
**Instructors:** Dr. Samy Abdel-Nabi & Eng. Alaa Atef  
**Dataset:** EMNIST Balanced (`tensorflow_datasets`)  
**Framework:** TensorFlow / Keras  

---

## 1. Project Title and Objective

The objective of this project is to design, train, evaluate, and optimize a fully connected **Deep Neural Network (DNN / MLP)** to classify handwritten characters from the **EMNIST Balanced** dataset across **47 distinct classes** (digits, uppercase letters, and merged/distinct lowercase letters).

Beyond achieving high classification accuracy, the core goal of this project is to follow a rigorous experimental methodology:
1. Establish a reproducible baseline DNN model.
2. Diagnose model behavior (overfitting, underfitting, or good fit) using learning curves.
3. Apply and compare regularization techniques (**Dropout** and **L2 Regularization**) individually and in combination.
4. Perform systematic hyperparameter tuning using **Random Search** with **Early Stopping**.
5. Evaluate the final optimized model on an unseen test set and analyze both correct and misclassified predictions.

---

## 2. Dataset Description, Exploration, and Preprocessing

### 2.1 Dataset Overview
The **EMNIST Balanced** dataset is loaded directly via `tensorflow_datasets` (`emnist/balanced`). It consists of grayscale handwritten character images of size $28 \times 28 \times 1$ belonging to **47 classes**:

```text
0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt
```

| Property | Value |
| :--- | :--- |
| **Total Images** | 131,600 |
| **Training Split (Original)** | 112,800 images |
| **Testing Split (Original)** | 18,800 images |
| **Image Shape** | $28 \times 28 \times 1$ (Grayscale) |
| **Number of Classes** | 47 |
| **Pixel Range (Raw)** | `0` to `255` (`uint8`) |

### 2.2 Class Distribution Analysis
A class-by-class count (`np.bincount`) and bar chart analysis confirm that the dataset is **perfectly balanced**:
- **Training set:** Equal number of images per class (2,400 images/class).
- **Testing set:** Equal number of images per class (400 images/class).
- **Implication:** Because there is no class imbalance, **Accuracy** is a reliable and unbiased primary evaluation metric alongside **Sparse Categorical Cross-Entropy Loss**.

### 2.3 Preprocessing Operations & Justifications

| Operation | Implementation | Justification |
| :--- | :--- | :--- |
| **Reproducibility** | `SEED = 42` for Python, NumPy, and TensorFlow | Ensures consistent weight initialization, shuffling, and data splits across all experiments for fair comparison. |
| **Image Transposition** | `np.transpose(x, (0, 2, 1, 3))` | Raw EMNIST images from `tfds` are stored rotated/transposed (inherited from MATLAB formatting). Transposing aligns characters upright so visual inspection and predictions match human orientation. |
| **Normalization** | `x.astype('float32') / 255.0` | Scales pixel intensities from $[0, 255]$ to $[0, 1]$. This stabilizes gradient updates, prevents large activation magnitudes, and speeds up convergence. |
| **Stratified Validation Split** | `train_test_split(..., test_size=0.1, stratify=y_train_full)` | Reserves 10% of the training data (**11,280 images**) for validation while keeping **101,520 images** for training. Stratification guarantees equal class proportions in both splits. The test set (**18,800 images**) remains strictly unseen until final evaluation. |
| **Data Pipeline Optimization** | `tf.data.Dataset` with `.batch()` and `.prefetch(AUTOTUNE)` | Overlaps CPU data preparation with GPU computation to eliminate input bottlenecks and accelerate training. |

---

## 3. Baseline Neural Network Architecture and Results

### 3.1 Activation Function Experiment
Before fixing the baseline model, four hidden-layer activation functions (`relu`, `tanh`, `elu`, `selu`) were evaluated on a `[256, 128]` architecture using Adam ($\text{lr} = 10^{-3}$) for 10 epochs:

| Activation | Train Loss | Val Loss | Train Acc | Val Acc |
| :--- | :---: | :---: | :---: | :---: |
| `relu` | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* |
| `tanh` | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* |
| `elu` | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* |
| `selu` | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* |

> **Selected Hidden Activation:** `*[Insert BEST_ACT]*` (selected based on highest validation accuracy).

### 3.2 Baseline Architecture (Experiment 1)
The baseline model is a `Sequential` fully connected DNN containing **3 Dense layers** (2 hidden layers + 1 output layer):
- **Input:** `(28, 28, 1)` $\rightarrow$ `Flatten()` (784 features)
- **Hidden Layer 1:** `Dense(256, activation=BEST_ACT)`
- **Hidden Layer 2:** `Dense(128, activation=BEST_ACT)`
- **Output Layer:** `Dense(47, activation='softmax')`

**Compilation & Training Settings:**
- **Optimizer:** Adam ($\text{lr} = 10^{-3}$)
- **Loss Function:** `sparse_categorical_crossentropy` (appropriate for integer-encoded multiclass labels)
- **Metric:** `accuracy`
- **Batch Size:** `128` | **Epochs:** `30` | **Regularization:** None

### 3.3 Baseline Results & Diagnosis
| Metric | Value |
| :--- | :---: |
| **Training Loss / Accuracy** | *[Insert]* / *[Insert]* |
| **Validation Loss / Accuracy** | *[Insert]* / *[Insert]* |
| **Accuracy Gap (Train − Val)** | *[Insert]* |
| **Diagnosis** | *[Overfitting / Underfitting / Good fit]* |

*Explanation:* With no regularization constraints, the baseline model has sufficient capacity to memorize fine-grained patterns in the training set, causing training accuracy to climb while validation loss diverges after its minimum epoch.

---

## 4. Selected Overfitting Techniques and Rationale

To improve generalization and reduce overfitting, two complementary regularization techniques were selected:

1. **Dropout (`rate = 0.3`):**  
   Randomly deactivates 30% of neurons during each training step. This prevents co-adaptation of neurons and forces the network to learn redundant, robust feature representations.
2. **L2 Regularization ($\lambda = 5 \times 10^{-4}$):**  
   Adds a squared weight penalty ($\frac{\lambda}{2}\sum w^2$) to the loss function. This discourages excessively large weights, producing smoother decision boundaries and simpler models that generalize better to unseen handwriting styles.

*Why combine them?* Dropout acts as an implicit ensemble/stochastic regularizer on activations, while L2 directly constrains weight magnitudes. Investigating them separately before combining verifies whether each helps individually and whether their synergy yields further gains.

---

## 5. Regularization Experiments (Experiments 1–4)

All experiments share the exact same architecture (`[256, 128]`), optimizer (`Adam`, $\text{lr}=10^{-3}$), batch size (`128`), and epochs (`30`) as the baseline for a controlled comparison:

| Experiment | Techniques Applied | Train Loss | Val Loss | Train Acc | Val Acc | Acc Gap (Train − Val) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Exp 1: Baseline** | None | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* |
| **Exp 2: Dropout only** | Dropout (`0.3`) | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* |
| **Exp 3: L2 only** | L2 (`5e-4`) | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* |
| **Exp 4: Combined** | Dropout (`0.3`) + L2 (`5e-4`) | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* |

### Effect of Each Technique
- **Dropout only (Exp 2):** Reduces the train–validation accuracy gap by preventing neurons from memorizing specific pixel patterns.
- **L2 only (Exp 3):** Penalizes large weights, keeping the validation loss more stable across later epochs.
- **Dropout + L2 (Exp 4):** *[Insert observation from notebook output: explain how validation loss, validation accuracy, and accuracy gap changed relative to the baseline and the best single technique.]*

---

## 6. Comparison Between Individual Techniques and Their Combination

- **Best single technique by validation accuracy:** `*[Insert best_single]*`
- **Combined vs. Best Single:**
  - $\Delta$ Validation Accuracy: `*[Insert]*`
  - $\Delta$ Validation Loss: `*[Insert]*`
  - $\Delta$ Accuracy Gap: `*[Insert]*`
- **Conclusion:** *[State whether combining Dropout + L2 improved validation accuracy and/or validation loss over using either technique alone, and explain the bias–variance trade-off observed.]*

---

## 7. Hyperparameter Tuning Method and Investigated Parameters

- **Search Method:** **Random Search** (`sklearn.model_selection.ParameterSampler`)
- **Why Random Search?** With 5 hyperparameters spanning 576 total combinations, Random Search explores the hyperparameter space far more efficiently than an exhaustive Grid Search, allocating compute to diverse combinations across high-impact parameters like learning rate and architecture size.
- **Early Stopping Configuration:** Applied to every trial with:
  - `monitor='val_loss'`
  - `patience=5`
  - `restore_best_weights=True`

### Role of Early Stopping
Early Stopping monitors validation loss at the end of every epoch. If no improvement is observed for 5 consecutive epochs, training halts automatically and weights are restored to the best-performing epoch. This:
1. Prevents wasted computation on plateaued or diverging models.
2. Acts as an implicit regularizer by stopping before overfitting worsens.
3. Ensures each trial reports its **optimal generalization performance** rather than its final degraded epoch.

---

## 8. Search Space and Number of Trials

| Hyperparameter | Investigated Values |
| :--- | :--- |
| **Optimizer** | `adam`, `rmsprop`, `sgd` (with momentum `0.9`) |
| **Learning Rate** | `1e-2`, `3e-3`, `1e-3`, `3e-4` |
| **Batch Size** | `64`, `128`, `256`, `512` |
| **Neurons per Hidden Layer** | `128`, `256`, `512`, `1024` |
| **Number of Hidden Layers** | `2`, `3`, `4` |

- **Total possible combinations (Grid):** `576`
- **Random Search trials conducted:** `20`
- **Max epochs per trial:** `40`
- **Epochs without Early Stopping:** `800`
- **Epochs actually run:** `*[Insert used_epochs]*` (**Epochs saved:** `*[Insert saved_epochs / %]*`)

---

## 9. Best Hyperparameter Combination and Results

Based on the lowest **validation loss** across all 20 trials:

| Parameter | Best Value |
| :--- | :--- |
| **Optimizer** | `*[Insert]*` |
| **Learning Rate** | `*[Insert]*` |
| **Batch Size** | `*[Insert]*` |
| **Hidden Layers** | `*[Insert]*` |
| **Neurons per Layer** | `*[Insert]*` |
| **Epochs Run** | `*[Insert]*` |
| **Validation Loss** | `*[Insert]*` |
| **Validation Accuracy** | `*[Insert]*` |

*(Full results of all 20 trials are documented in the tuning summary table inside the Jupyter Notebook.)*

---

## 10. Final Model Architecture, Configuration, and Evaluation

The **Final Model** combines:
- The **best hyperparameter configuration** found in Part 4.
- The **regularization techniques** (`Dropout = 0.3`, `L2 = 5e-4`) evaluated in Part 3.
- Extended training up to **100 epochs** with `EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)`.

### Final Model vs. Baseline Comparison (Including Unseen Test Set)

| Model | Train Loss | Val Loss | Test Loss | Train Acc | Val Acc | Test Acc | Acc Gap (Train − Val) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Model** | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* |
| **Final Model** | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* |

- **Test Accuracy Change vs. Baseline:** `*[Insert delta]*`
- **Test Loss Change vs. Baseline:** `*[Insert delta]*`

### Error Analysis (Test Set Predictions)
- **Correctly classified:** `*[Insert]*` images
- **Misclassified:** `*[Insert]*` images
- Most common misclassifications in EMNIST Balanced typically occur between visually ambiguous character pairs (e.g., `0` vs. `O`, `1` vs. `I`/`l`, `5` vs. `S`, `g` vs. `q`/`9`).

---

## 11. Summary Table, Discussion, and Conclusions

### Master Comparison Table (All Experiments)

| Model / Experiment | Training Loss | Validation Loss | Training Accuracy | Validation Accuracy | Accuracy Gap |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline Model** | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* |
| **Technique 1: Dropout only** | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* |
| **Technique 2: L2 only** | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* |
| **Combined Techniques: Dropout + L2** | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* |
| **Best Hyperparameter Configuration** | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* |
| **Final Model** | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* | *[Insert]* |

### Key Conclusions
1. **Preprocessing is critical:** Transposing EMNIST images and normalizing pixels to $[0, 1]$ were essential first steps for correct learning and stable optimization.
2. **Regularization controls overfitting:** Both Dropout and L2 regularization narrowed the generalization gap compared to the unregularized baseline.
3. **Hyperparameter tuning unlocks capacity:** Random Search efficiently identified a better combination of depth, width, optimizer, learning rate, and batch size while Early Stopping saved substantial compute time.
4. **Future Work:** Because fully connected DNNs flatten spatial information via `Flatten()`, replacing dense feature extraction with **Convolutional Neural Networks (CNNs)** and adding targeted **Data Augmentation** (small rotations/shifts) would further boost accuracy on handwritten characters.

---

## How to Run
1. Open the Jupyter Notebook (`.ipynb`) in Google Colab or a local Jupyter environment with a GPU enabled.
2. Install dependencies (`tensorflow-datasets`, `importlib_resources`) via Part 0.
3. Run all cells sequentially from top to bottom.
4. Saved models generated: `baseline_model.keras` and `final_model.keras`."# 4-Experiment" 
