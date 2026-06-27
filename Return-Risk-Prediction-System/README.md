# 📦 Return Risk Prediction System for E-Commerce

A complete end-to-end machine learning project that predicts whether a purchased product is likely to be returned, built as part of an internship in AI & Data Science.

---

## Problem Statement

Product returns cost e-commerce companies billions of dollars annually — in logistics, restocking, and lost revenue. The goal of this project is to **predict return risk before dispatch** using customer behaviour, order details, and product review sentiment, enabling proactive interventions like targeted follow-ups, better packaging, or adjusted return policies.

---

## Dataset

A realistic synthetic dataset of **5,000 e-commerce orders** was generated using Python (see `data/generate_data.py`). Return labels were derived using a combination of business logic rules:

| Column | Description |
|---|---|
| `Customer_ID`, `Order_ID` | Identifiers |
| `Age`, `Gender` | Customer demographics |
| `Category`, `Brand` | Product information |
| `Price`, `Discount_Percent` | Pricing details |
| `Delivery_Time_Days` | Fulfilment speed |
| `Previous_Returns` | Customer return history |
| `Customer_Rating`, `Seller_Rating` | Ratings |
| `Review_Text` | Free-text product review |
| `Review_Sentiment` | Positive / Neutral / Negative |
| `Payment_Method` | COD, UPI, Card, etc. |
| `Product_Size` | For clothing/footwear |
| `Season`, `Festival_Sale` | Temporal context |
| `Return_Label` | **Target** (0 = No Return, 1 = Return) |

---

## Project Structure

```
Return-Risk-Prediction-System/
│
├── data/
│   ├── generate_data.py        # Synthetic dataset generator
│   └── return_risk_data.csv    # Generated dataset (after running script)
│
├── models/
│   ├── gradient_boosting_model.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── scaler.pkl
│   ├── label_encoders.pkl
│   ├── train_columns.pkl
│   ├── shap_explainer.pkl
│   ├── shap_sample.csv
│   ├── model_comparison.csv
│   ├── roc_curve.png
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── shap_summary.png
│   └── shap_bar.png
│
├── notebooks/
│   └── eda_and_model.ipynb     # EDA, visualisations, SHAP walkthrough
│
├── app.py                      # Streamlit dashboard
├── train_model.py              # Training pipeline
├── predict.py                  # Inference functions
├── preprocess.py               # Full preprocessing pipeline
├── requirements.txt
└── README.md
```

---

## Workflow

```
Raw Data
   │
   ▼
Missing Value Handling (median / mode fill)
   │
   ▼
Outlier Treatment (IQR capping)
   │
   ▼
Feature Engineering
 ─ Price buckets (Low / Mid / High)
 ─ High Discount flag (≥ 40%)
 ─ Long Delivery flag (> 7 days)
 ─ Repeat Returner flag (≥ 3 previous returns)
 ─ Review text length
   │
   ▼
Text Preprocessing (NLTK)
 ─ Lower-case, punctuation/digit removal
 ─ Stopword removal
 ─ Lemmatization
 ─ TF-IDF vectorisation (top 50 unigrams + bigrams)
   │
   ▼
Encoding
 ─ Label Encoding (Brand, Review_Sentiment)
 ─ One-Hot Encoding (Gender, Category, Payment Method, Season, Size)
   │
   ▼
Standard Scaling (all numeric features)
   │
   ▼
Model Training (80/20 stratified split)
 ─ Logistic Regression
 ─ Random Forest
 ─ Gradient Boosting  ← selected
   │
   ▼
SHAP Explainability
   │
   ▼
Streamlit Dashboard
```

---

## Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | ~0.672 | ~0.672 | ~0.607 | ~0.638 | ~0.726 |
| Random Forest | ~0.659 | ~0.663 | ~0.578 | ~0.617 | ~0.714 |
| **Gradient Boosting** | **~0.664** | **~0.659** | **~0.609** | **~0.633** | **~0.711** |

> Gradient Boosting was selected as the final model for its balance between precision and recall, and because it natively provides reliable feature importances compatible with SHAP TreeExplainer.

---

## Business Insights

- 📦 Products with delivery times **> 7 days** show significantly higher return rates.
- 🔁 Customers with **3+ previous returns** are the highest-risk segment.
- 👗 **Clothing and Footwear** categories have the highest return rates due to sizing mismatches.
- 🏷️ **Discounts above 40%** correlate with higher returns — likely impulse purchases.
- 💬 **Negative review sentiment** is the single strongest predictor of a return.
- 💳 **Cash-on-delivery** orders show ~8% higher return probability.
- 🎉 **Festival sale** orders carry slightly elevated return risk.

---

## How to Run

### 1. Clone the repository
```bash
git clone https://github.com/your-username/Return-Risk-Prediction-System.git
cd Return-Risk-Prediction-System
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate the dataset
```bash
python data/generate_data.py
```

### 4. Train the model
```bash
python train_model.py
```

### 5. Launch the Streamlit dashboard
```bash
streamlit run app.py
```

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| Pandas, NumPy | Data manipulation |
| NLTK | Text preprocessing |
| Scikit-Learn | ML models, preprocessing |
| SHAP | Model explainability |
| Matplotlib, Seaborn | Static visualisations |
| Plotly | Interactive charts |
| Streamlit | Web dashboard |

---

## Future Improvements

- Use a real e-commerce dataset (e.g., from Flipkart or Amazon public data).
- Try XGBoost or LightGBM for better performance.
- Add a BERT-based sentiment classifier instead of the label column.
- Deploy the app on Streamlit Cloud or Hugging Face Spaces.
- Build a feedback loop to retrain the model on new return data monthly.

---

## Author

**Janhvi Zarekar**  
B.E. Artificial Intelligence & Data Science  
Ajeenkya DY Patil School of Engineering, Pune  
[LinkedIn](https://linkedin.com/in/janhvi-zarekar-838917348) · [Email](mailto:zarekarjanhvi01@gmail.com)
