import joblib
import numpy as np
import pandas as pd

from preprocess import build_feature_matrix

# Load artefacts 
MODEL         = joblib.load("models/gradient_boosting_model.pkl")
TFIDF         = joblib.load("models/tfidf_vectorizer.pkl")
SCALER        = joblib.load("models/scaler.pkl")
LE_DICT       = joblib.load("models/label_encoders.pkl")
TRAIN_COLUMNS = joblib.load("models/train_columns.pkl")
EXPLAINER     = joblib.load("models/shap_explainer.pkl")


def _preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Internal helper: run preprocess pipeline in inference mode."""
    X, _, _, _, _ = build_feature_matrix(
        df,
        tfidf=TFIDF,
        scaler=SCALER,
        le_dict=LE_DICT,
        fit=False,
        train_columns=TRAIN_COLUMNS,
    )
    return X


def predict_single(row_dict: dict):
    
    df_row = pd.DataFrame([row_dict])
    X      = _preprocess(df_row)

    label       = int(MODEL.predict(X)[0])
    probability = float(MODEL.predict_proba(X)[0][1])
    shap_vals   = EXPLAINER.shap_values(X)[0]      # shape: (n_features,)

    return label, probability, shap_vals, X.columns.tolist()


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    
    X = _preprocess(df)

    labels        = MODEL.predict(X)
    probabilities = MODEL.predict_proba(X)[:, 1]

    result_df = df.copy()
    result_df["Return_Label"]       = labels
    result_df["Return_Probability"] = probabilities.round(4)

    return result_df
