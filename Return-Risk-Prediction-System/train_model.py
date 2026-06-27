import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model   import LogisticRegression
from sklearn.ensemble       import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics        import (accuracy_score, precision_score,
                                    recall_score, f1_score,
                                    roc_auc_score, roc_curve,
                                    confusion_matrix, classification_report)
import shap

from preprocess import build_feature_matrix

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_PATH   = "data/return_risk_data.csv"
MODELS_DIR  = "models"
os.makedirs(MODELS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Load Data
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  Return Risk Prediction System — Model Training")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"\n[INFO] Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"[INFO] Return rate  : {df['Return_Label'].mean():.2%}")
y = df["Return_Label"].values

# 3. Preprocess (fit mode — encoders / scalers are learned here)

print("\n[INFO] Running preprocessing pipeline …")
X, tfidf, scaler, le_dict, train_columns = build_feature_matrix(
    df, fit=True
)
print(f"[INFO] Feature matrix shape: {X.shape}")

# 4. Train / Test split (stratified)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"[INFO] Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Define models
# ─────────────────────────────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
    "Random Forest":        RandomForestClassifier(n_estimators=100, random_state=42,
                                                   n_jobs=-1),
    "Gradient Boosting":    GradientBoostingClassifier(n_estimators=150,
                                                       learning_rate=0.1,
                                                       max_depth=4,
                                                       random_state=42),
}


# ─────────────────────────────────────────────────────────────────────────────
# 6. Train, evaluate and compare
# ─────────────────────────────────────────────────────────────────────────────
results = []

print("\n[INFO] Training and evaluating models …\n")

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_proba)

    # 5-fold cross-validation F1
    cv_f1 = cross_val_score(model, X_train, y_train,
                             cv=5, scoring="f1").mean()

    results.append({
        "Model":     name,
        "Accuracy":  round(acc,  4),
        "Precision": round(prec, 4),
        "Recall":    round(rec,  4),
        "F1 Score":  round(f1,   4),
        "ROC-AUC":   round(auc,  4),
        "CV F1":     round(cv_f1, 4),
    })
    print(f"  {name:25s} | Acc={acc:.4f} | F1={f1:.4f} | AUC={auc:.4f}")

results_df = pd.DataFrame(results)
print("\n[INFO] Model Comparison:\n")
print(results_df.to_string(index=False))

# Save comparison table
results_df.to_csv("models/model_comparison.csv", index=False)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Select Gradient Boosting as final model
# ─────────────────────────────────────────────────────────────────────────────
best_model = models["Gradient Boosting"]
y_pred     = best_model.predict(X_test)
y_proba    = best_model.predict_proba(X_test)[:, 1]

print("\n[INFO] Final Model: Gradient Boosting")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=["No Return", "Return"]))


# ─────────────────────────────────────────────────────────────────────────────
# 8. Save artefacts
# ─────────────────────────────────────────────────────────────────────────────
joblib.dump(best_model,    "models/gradient_boosting_model.pkl")
joblib.dump(tfidf,         "models/tfidf_vectorizer.pkl")
joblib.dump(scaler,        "models/scaler.pkl")
joblib.dump(le_dict,       "models/label_encoders.pkl")
joblib.dump(train_columns, "models/train_columns.pkl")

print("\n[INFO] Artefacts saved to models/")


# 9. Plots

# ROC Curve 
plt.figure(figsize=(8, 5))
for name, model in models.items():
    fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
    auc_val = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})")

plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Model Comparison")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("models/roc_curve.png", dpi=120)
plt.close()

# Confusion Matrix 
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Return", "Return"],
            yticklabels=["No Return", "Return"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix — Gradient Boosting")
plt.tight_layout()
plt.savefig("models/confusion_matrix.png", dpi=120)
plt.close()

# Feature Importance (top 20) 
feat_imp = pd.Series(best_model.feature_importances_,
                     index=X_train.columns).sort_values(ascending=False)[:20]

plt.figure(figsize=(8, 6))
sns.barplot(x=feat_imp.values, y=feat_imp.index, palette="viridis")
plt.xlabel("Importance Score")
plt.title("Top 20 Feature Importances — Gradient Boosting")
plt.tight_layout()
plt.savefig("models/feature_importance.png", dpi=120)
plt.close()

# 10. SHAP Explainability

print("\n[INFO] Computing SHAP values (sample of 300 rows) …")

X_sample = X_test.sample(n=min(300, len(X_test)), random_state=42)

explainer   = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_sample)

# Save explainer + sample for Streamlit dashboard
joblib.dump(explainer, "models/shap_explainer.pkl")
X_sample.to_csv("models/shap_sample.csv", index=False)

# -- SHAP Summary Plot --------------------------------------------------------
plt.figure()
shap.summary_plot(shap_values, X_sample, show=False, max_display=20)
plt.tight_layout()
plt.savefig("models/shap_summary.png", dpi=120, bbox_inches="tight")
plt.close()

# -- SHAP Bar Plot ------------------------------------------------------------
plt.figure()
shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False,
                  max_display=20)
plt.tight_layout()
plt.savefig("models/shap_bar.png", dpi=120, bbox_inches="tight")
plt.close()

print("\n[INFO] SHAP plots saved to models/")
print("\n[DONE] Training complete.\n")
