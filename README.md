# Financial Behavior ML 

This project was inspired by a friend who frequently exaggerates his financial status.

The models **context-dependent financial misreporting behavior** using machine learning.

Instead of assuming a fixed rule, we simulate how people **exaggerate income differently depending on social context** (e.g., friends, family, dates), and train models to learn these patterns.

---

## 🚀 Project Overview

We build a synthetic dataset that mimics human behavior:

- People **overstate income differently** depending on context
- Spending and savings also vary by context
- Noise is added to simulate real-world uncertainty

The goal is to:

1. Predict **actual income**
2. Predict **savings**
3. Detect whether someone is **lying (bluffing)**

---
## 📊 Evaluation

We evaluate the model using both regression and classification metrics.

### Regression Performance

- **MAE (Mean Absolute Error)**: measures the average prediction error  
- **R² Score**: measures how well the model explains variance  

Results show that:

- The model achieves a high R², indicating strong overall fit
- Prediction errors remain low relative to the scale of income

### Classification Performance

- **Accuracy**: overall correctness of bluff detection  
- **Classification Report**: precision, recall, and F1-score  

The classifier successfully detects exaggerated financial claims with high confidence.

---

## 📈 Key Observations

- Predictions closely follow the ground truth trend  
- Variance increases due to context-dependent behavior  
- The model captures both:
  - numerical relationships
  - behavioral patterns  

---

## 🧠 Important Insight
```
Without context, the model learns a simplified average rule: y ≈ 0.6x

With context, the model learns: y = f(x, context)
```

Where:

- `context ∈ {friend, family, date}`
- Each context has different exaggeration behavior

This demonstrates that incorporating context is critical for modeling human behavior.

---

## 🧪 Dataset Design

Synthetic data is generated with:

- `claimed_income`
- `item_price`
- `context`
- `actual_income`
- `savings`
- `is_lying`

### Behavior Rules

| Context | Income Multiplier | Behavior |
|--------|------------------|--------|
| friend | lower (more exaggeration) | show-off |
| family | higher (more honest) | realistic |
| date   | moderate | impression management |

Noise is added to simulate real-world variability.

---

## 🤖 Models

We use **Random Forest** for all tasks:

- Regression → predict actual income
- Regression → predict savings
- Classification → detect lying

---

## 📊 Example Output

===== Prediction Summary =====

Context: Friend  
Claimed Income: 70,000  
Item Price: 4,000

Estimated Actual Income: 43,166   
Estimated Savings: 4,177

Income Exaggeration: Yes  
Purchase Pressure: No  
Lying Detection: Positive  
Lying Probability: 99.00%

---

## 📈 Visualization

### 1. True vs Predicted

- Points align along identity line → model learns overall trend
- Spread increases due to context variation

### 2. Context-based Distribution

Different contexts form distinct clusters:

- Friend → lower region
- Family → higher region
- Date → middle

👉 This shows the model captures **behavioral differences**, not just numerical relationships.

![Prediction Plot](images/distribution.png)

---

## 🔍 Key Findings

- High R² is expected due to controlled data generation
- Context introduces **structured variance**
- Model successfully learns **human-like behavior patterns**
- Without context, model collapses to an average rule

---

## 🧠 Insight

This project is not just regression.

It is:

> **Behavior Modeling using Machine Learning**

---

## 🏗️ Project Structure

```
financial-behavior-ml/
│
├── src/
│   ├── data.py        # data generation
│   ├── train.py       # model training
│   ├── predict.py     # prediction logic
│
├── models/            # saved models (optional)
├── main.py            # entry point
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

▶️ Run
```
python main.py
```

📌 Future Work
	•	Add real-world dataset
	•	Improve classification logic
	•	Deploy as API (FastAPI)
	•	Build web interface (Streamlit)
	•	Add explainability (SHAP)