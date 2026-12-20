# ExplainAbility_Tools

# Explainable AI (XAI) Laboratory

## Learning SHAP, LIME, Feature Importance and Model Cards for Trustworthy AI

**Laboratory:** AI Security Lab  
**Subject:** Explainable Artificial Intelligence (XAI)  
**Programming Language:** Python  
**Framework:** Scikit-learn  
**Application Domain:** Cybersecurity and Intrusion Detection  
**Operating Environment:** Fedora Linux

---

## 1. Introduction

Machine Learning models can make predictions, identify patterns and classify data. However, some models make decisions in ways that are difficult for humans to understand.

For example, an intrusion detection model might classify a network connection as malicious without clearly explaining why.

Consider the following prediction:

```text
Network Traffic Classification

Prediction: MALICIOUS
Confidence: 98%

Question:
Why did the model classify this connection as malicious?
```

Was it the packet size? Was the connection duration unusual? Did the destination port contribute to the decision?

**Explainable Artificial Intelligence (XAI)** provides techniques for understanding and interpreting how machine learning models make decisions.

XAI is particularly important in high-stakes applications such as:

- Cybersecurity and intrusion detection.
- Healthcare diagnosis.
- Financial fraud detection.
- Credit scoring.
- Law enforcement.
- Autonomous systems.

The objective of this laboratory is to understand and implement four important explainability approaches:

1. SHAP
2. LIME
3. Feature Importance
4. Model Cards

---

## 2. Learning Objectives

By completing this laboratory, I should be able to:

1. Explain the purpose of Explainable AI.
2. Differentiate between interpretable and black-box models.
3. Understand global and local model explanations.
4. Install and use the SHAP Python library.
5. Generate individual prediction explanations using LIME.
6. Calculate and visualise feature importance.
7. Understand the purpose and structure of Model Cards.
8. Apply explainability techniques to cybersecurity datasets.
9. Evaluate the limitations of explainability techniques.
10. Understand the relationship between explainability, trustworthiness and AI security.

---

## 3. Understanding the Four Explainability Techniques

### 3.1 SHAP (SHapley Additive exPlanations)

SHAP is a model explanation technique based on Shapley values from cooperative game theory.

It estimates how much each input feature contributes to a model's prediction.

Example:

```text
Prediction: MALICIOUS

Feature Contributions:

Packet Length       +0.35
Flow Duration       +0.25
Packet Frequency    +0.20
Destination Port    +0.10
Protocol            -0.05
```

Positive contributions push the prediction towards the target class, while negative contributions push it away.

**What SHAP helps us understand:**

- Which features influence predictions.
- How features contribute to individual predictions.
- Which features are important across a dataset.
- Why a model classified a particular network connection as malicious.

Installation:

```bash
pip install shap
```

Important concepts:

- Shapley values.
- Local explanations.
- Global explanations.
- Feature contributions.
- Summary plots.
- Waterfall plots.

### 3.2 LIME (Local Interpretable Model-Agnostic Explanations)

LIME explains individual predictions by approximating a complex model locally with a simpler interpretable model.

Suppose our intrusion detection model classifies a network connection as malicious.

LIME can help identify the features that influenced that particular prediction.

Example:

```text
Prediction: MALICIOUS

Explanation:

High packet frequency       Malicious
Unusual flow duration       Malicious
Low packet size             Benign
Normal protocol             Benign
```

LIME is particularly useful when investigating individual suspicious connections.

Installation:

```bash
pip install lime
```

Important concepts:

- Local interpretability.
- Model-agnostic explanations.
- Feature perturbation.
- Local surrogate models.
- Prediction explanations.

### 3.3 Feature Importance

Feature importance identifies which input variables contribute most to a model's predictive performance or decisions.

For example, a Random Forest intrusion detection model may produce:

| Feature | Importance |
|---|---:|
| Flow Duration | 0.28 |
| Packet Length | 0.24 |
| Packet Frequency | 0.19 |
| Destination Port | 0.17 |
| Protocol | 0.12 |

These values are illustrative.

Feature importance helps answer:

**Which network characteristics does our machine learning model rely on most?**

Two approaches worth studying:

1. Built-in Random Forest feature importance.
2. Permutation importance using Scikit-learn.

Installation:

```bash
pip install scikit-learn matplotlib pandas
```

### 3.4 Model Cards

Model Cards are documentation frameworks for recording the characteristics, intended applications and limitations of machine learning models.

Unlike SHAP and LIME, Model Cards do not directly explain individual predictions.

They document the model as a whole.

A Model Card should include:

| Section | Information |
|---|---|
| Model name | CICIDS2017 Intrusion Detector |
| Model architecture | Random Forest |
| Intended use | Network intrusion detection |
| Training dataset | CICIDS2017 |
| Evaluation metrics | Accuracy, Precision, Recall, F1 |
| Explainability | SHAP and LIME |
| Limitations | Dataset bias and concept drift |
| Security considerations | False negatives and adversarial manipulation |
| Human oversight | Security analyst verification |

The objective is transparency, accountability and responsible model deployment.

---

## 4. Understanding Global and Local Explainability

Two important concepts underpin explainable AI.

### Global Explainability

Global explanations describe the overall behaviour of a model.

Example:

Which network traffic features are most influential across the entire CICIDS2017 test dataset?

Tools:

- Global SHAP summaries.
- Feature importance.
- Permutation importance.

### Local Explainability

Local explanations describe an individual prediction.

Example:

Why did the model classify this particular network connection as malicious?

Tools:

- Individual SHAP explanations.
- LIME explanations.
- SHAP waterfall plots.

Understanding this distinction is essential when comparing explainability techniques.

---

## 5. Laboratory Environment Setup

Create a dedicated Python environment for the experiment.

```bash
mkdir -p ~/CyberLabs/AI-Security-Lab/XAI-Laboratory

cd ~/CyberLabs/AI-Security-Lab/XAI-Laboratory

python -m venv .venv

source .venv/bin/activate
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn
pip install scikit-learn shap lime jupyterlab
```

Verify installations:

```bash
python -c "import sklearn, shap, lime, pandas, matplotlib; print('XAI LAB READY')"
```

Start JupyterLab:

```bash
jupyter lab
```

---

## 6. Practical Exercise 1: Feature Importance

Objective: Train a Random Forest model and identify its most influential features.

Create:

```text
01_feature_importance.py
```

Implementation:

```python
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

# Load demonstration dataset
data = load_breast_cancer(as_frame=True)

X = data.data
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Built-in feature importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nFEATURE IMPORTANCE")
print(importance.head(10))

# Visualise
importance.head(10).sort_values().plot(kind="barh")

plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()

# Permutation importance
result = permutation_importance(
    model,
    X_test,
    y_test,
    n_repeats=10,
    random_state=42
)

print("\nPERMUTATION IMPORTANCE")

for name, value in sorted(
    zip(X.columns, result.importances_mean),
    key=lambda item: item[1],
    reverse=True
)[:10]:
    print(f"{name}: {value:.4f}")
```

Note: This first exercise uses a publicly available demonstration dataset. It is not a cybersecurity dataset. The purpose is to learn the technique before applying it to network traffic.

---

## 7. Practical Exercise 2: SHAP

Objective: Generate global and local explanations.

Create:

```text
02_shap_explanations.py
```

Implementation:

```python
import shap

# Reuse the trained Random Forest model
# from Exercise 1

explainer = shap.TreeExplainer(model)

shap_values = explainer(X_test)

# Global explanation
shap.plots.bar(shap_values)

# Feature distribution
shap.plots.beeswarm(shap_values)

# Explain one prediction
shap.plots.waterfall(shap_values[0])
```

Investigate:

1. Which features have the greatest influence?
2. Which features push predictions towards one class?
3. Which features push predictions away from that class?
4. Are the explanations consistent with feature importance?

Note: SHAP output structures can differ depending on the model, library version and number of classes. Inspect the output before assuming a particular class or array shape.

---

## 8. Practical Exercise 3: LIME

Objective: Explain one individual model prediction.

Create:

```text
03_lime_explanations.py
```

Implementation:

```python
from lime.lime_tabular import LimeTabularExplainer

explainer = LimeTabularExplainer(
    training_data=X_train.values,
    feature_names=X_train.columns.tolist(),
    class_names=data.target_names.tolist(),
    mode="classification",
    random_state=42
)

# Select one test observation
instance = X_test.iloc[0].values

explanation = explainer.explain_instance(
    instance,
    model.predict_proba,
    num_features=10
)

print("\nLIME EXPLANATION")

for feature, weight in explanation.as_list():
    print(feature, weight)

explanation.save_to_file("lime_explanation.html")
```

Investigate:

1. Why was the selected observation classified as it was?
2. Which features contributed most to the explanation?
3. How does LIME compare with SHAP?
4. Do the two techniques provide similar explanations?

---

## 9. Practical Exercise 4: Model Card

Objective: Document the characteristics and limitations of our trained model.

Create:

```text
MODEL_CARD.md
```

Use this template:

```markdown
# Model Card: Random Forest Classifier

## Model Overview

Model Name: Random Forest Classifier

Model Type: Supervised Machine Learning

Architecture: Random Forest

Framework: Scikit-learn

## Intended Use

Classification of observations using learned patterns.

## Dataset

Dataset: Breast Cancer Wisconsin (Diagnostic)

Purpose: Initial explainability demonstration.

## Evaluation

Accuracy:
Precision:
Recall:
F1-score:

## Explainability

Techniques:
- SHAP
- LIME
- Feature Importance
- Permutation Importance

## Limitations

- Dataset-specific performance.
- Potential bias in learned patterns.
- Feature importance does not establish causality.
- SHAP and LIME explanations are approximations.

## Security Considerations

- Model manipulation.
- Adversarial inputs.
- Data poisoning.
- Unreliable predictions.

## Human Oversight

Model predictions should be evaluated within the intended
application context. High-impact decisions require appropriate
human review.
```

Replace the evaluation placeholders with actual experimental results.

---

## 10. Final Research Connection: Cybersecurity and CICIDS2017

After understanding the four techniques, the next stage is applying them to our cybersecurity research.

Research question:

**Can explainability techniques improve the transparency and auditability of machine learning-based network intrusion detection systems?**

Proposed experiment:

Compare:

1. Random Forest.
2. Classical Support Vector Machine.
3. Quantum Support Vector Classifier (QSVC), as a separate exploratory experiment.

Apply:

- SHAP.
- LIME.
- Permutation importance.
- Model Cards.

Evaluate:

| Evaluation Area | Research Question |
|---|---|
| Accuracy | How accurately does the model classify traffic? |
| Precision | How reliable are malicious predictions? |
| Recall | How many attacks are detected? |
| F1-score | What is the balance between precision and recall? |
| Explainability | Can we explain individual predictions? |
| Consistency | Do different explainers agree? |
| Security | Can adversarial inputs manipulate predictions? |
| Reliability | Do explanations remain useful under changing traffic conditions? |

Important: Explainability does not automatically make a model secure or trustworthy. Explanations themselves can be misleading, unstable or exploited.

We must also avoid claiming that an explanation establishes the actual cause of a prediction or that a model has quantum advantage simply because its predictions differ from a classical model.

---

## 11. Key References and Further Reading

1. Lundberg, S. M. and Lee, S. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS.

2. Ribeiro, M. T., Singh, S. and Guestrin, C. (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier.* KDD.

3. Breiman, L. (2001). *Random Forests.* Machine Learning.

4. Mitchell, M. et al. (2019). *Model Cards for Model Reporting.* FAT*.

5. NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).* 

Useful documentation:

- SHAP: https://shap.readthedocs.io/
- LIME: https://lime-ml.readthedocs.io/
- Scikit-learn: https://scikit-learn.org/stable/
- NIST AI RMF: https://www.nist.gov/itl/ai-risk-management-framework

---

## 12. Expected Laboratory Deliverables

By the end of this module, the repository should contain:

```text
XAI-Laboratory/
│
├── README.md
├── MODEL_CARD.md
│
├── 01_feature_importance.py
├── 02_shap_explanations.py
├── 03_lime_explanations.py
│
├── results/
│   ├── feature_importance.png
│   ├── lime_explanation.html
│   └── shap_explanations/
│
├── notebooks/
│   └── XAI_Experiments.ipynb
│
└── reports/
    └── XAI_Research_Notes.md
```

### Completion Criteria

- [ ] Explain the difference between global and local explainability.
- [ ] Successfully execute feature importance.
- [ ] Generate a SHAP summary plot.
- [ ] Generate an individual SHAP explanation.
- [ ] Generate a LIME explanation.
- [ ] Compare SHAP and LIME results.
- [ ] Produce a Model Card.
- [ ] Document limitations and observations.
- [ ] Apply the techniques to a cybersecurity dataset.

---

## 13. Final Learning Principle

The purpose of Explainable AI is not simply to make machine learning models produce predictions.

It is to help humans understand, question, evaluate and audit those predictions.

In cybersecurity, detecting an attack is important.

Understanding why the system detected it, whether that explanation is reliable, and whether the model can be trusted is equally important.

**Our ultimate objective is to build AI systems that are not only accurate, but also explainable, auditable, robust and secure.**
