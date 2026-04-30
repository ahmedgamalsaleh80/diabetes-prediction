# 🩺 Diabetes Prediction System
### Academic ML Project — NumPy-Only Implementation

---

## 🎯 Project Overview

A complete, explainable Machine Learning pipeline to predict **Diabetes (Yes/No)** from patient medical data.  
**Everything** is implemented from scratch using **NumPy only** — no scikit-learn, no TensorFlow, no PyTorch.

---

## 🏗️ Project Structure

```
diabetes_project/
├── data/
│   └── diabetes.csv          # PIMA-like dataset (768 patients, 8 features)
├── preprocessing.py          # Missing value imputation + Z-score normalization
├── kmeans.py                 # K-Means clustering (Low / Medium / High risk)
├── dbscan.py                 # DBSCAN outlier detection
├── svm.py                    # Linear SVM with hinge loss + gradient descent
├── model.py                  # Orchestrator + evaluation metrics
├── app.py                    # Streamlit GUI
├── requirements.txt
└── README.md
```

---

## 🧠 ML Pipeline

### 1. Preprocessing (`preprocessing.py`)
- Replace biologically impossible zeros with **column mean** (imputation)
- **Z-score normalization**: `(x - mean) / std`
- 80/20 train-test split

### 2. K-Means Clustering (`kmeans.py`)
- **k = 3** clusters: Low / Medium / High risk
- From scratch: random init → assign → update → convergence
- Risk level assigned by centroid mean score ranking

### 3. DBSCAN Outlier Detection (`dbscan.py`)
- Parameters: `eps=2.0`, `min_samples=5`
- Labels noise points as medical anomalies
- New samples checked against training neighborhood density

### 4. Linear SVM (`svm.py`)
- **Hinge loss**: `max(0, 1 - y·(w·x + b))`
- **L2 regularization**: prevents overfitting
- **Class-weighted gradient descent**: handles class imbalance
- 2000 epochs with shuffling each epoch

### 5. Evaluation (`model.py`)
All metrics computed from scratch:

| Metric    | Formula                        |
|-----------|--------------------------------|
| Accuracy  | (TP + TN) / Total              |
| Precision | TP / (TP + FP)                 |
| Recall    | TP / (TP + FN)                 |
| F1-Score  | 2 × Precision × Recall / Sum   |

---

## 📊 Results

| Metric    | Score  |
|-----------|--------|
| Accuracy  | ~83.7% |
| Precision | ~82.7% |
| Recall    | ~72.9% |
| F1-Score  | ~77.5% |

---

## 🚀 How to Run

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run the Streamlit app
```bash
streamlit run app.py
```

### Test the model directly
```bash
python3 model.py
```

---

## 🎯 Example Prediction

**Input:**
- Glucose: 148, BMI: 33.6, Age: 50, Pregnancies: 6, ...

**Output:**
```
Diabetes:   YES (Diabetic)
Risk Level: High Risk
Outlier:    No
SVM Score:  +1.433
```

---

## 🔑 Key Design Decisions

| Decision | Reason |
|----------|--------|
| NumPy only | Academic requirement — understand every line |
| Class-weighted SVM | Dataset has 65/35 imbalance; prevents bias toward majority |
| K=3 for K-Means | Maps naturally to Low/Medium/High clinical risk |
| DBSCAN eps=2.0 | In normalized space, catches ~10% anomalous records |
| Z-score normalization | Puts all features on same scale for SVM convergence |

---

## 👨‍💻 Academic Defense Notes

- **Why SVM?** Linear SVMs are highly interpretable — the weight vector `w` directly shows feature importance
- **Why K-Means?** Unsupervised clustering reveals patient subgroups without needing labels
- **Why DBSCAN?** Density-based method naturally handles irregular-shaped outlier regions
- **Why Z-score?** Required for gradient descent to converge efficiently across features with different scales
