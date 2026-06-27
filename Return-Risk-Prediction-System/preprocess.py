import re
import string
import warnings
import numpy as np
import pandas as pd

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

# Download NLTK resources (runs silently if already downloaded)
for resource in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

# ── Text preprocessing helpers ────────────────────────────────────────────────

_lemmatizer = WordNetLemmatizer()
_stop_words  = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """
    Lower-case, strip punctuation / digits, remove stopwords, lemmatize.
    Returns a clean string ready for TF-IDF.
    """
    if not isinstance(text, str):
        return ""

    # Lower-case
    text = text.lower()

    # Remove punctuation and digits
    text = re.sub(f"[{re.escape(string.punctuation)}0-9]", " ", text)

    # Tokenize
    tokens = text.split()

    # Remove stopwords and single-character tokens
    tokens = [t for t in tokens if t not in _stop_words and len(t) > 1]

    # Lemmatize
    tokens = [_lemmatizer.lemmatize(t) for t in tokens]

    return " ".join(tokens)


# ── Missing value handler ─────────────────────────────────────────────────────

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values with sensible defaults.
    Numeric → median.  Categorical → mode.
    """
    df = df.copy()

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for col in cat_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)

    return df


# ── Outlier treatment (IQR capping) ──────────────────────────────────────────

def treat_outliers(df: pd.DataFrame,
                   cols: list = None,
                   factor: float = 1.5) -> pd.DataFrame:
    """
    Cap outliers at [Q1 - factor*IQR, Q3 + factor*IQR] (Winsorisation).
    Only applied to the specified numeric columns.
    """
    df = df.copy()
    if cols is None:
        cols = ["Price", "Discount_Percent", "Delivery_Time_Days",
                "Previous_Returns", "Seller_Rating"]

    for col in cols:
        if col not in df.columns:
            continue
        q1  = df[col].quantile(0.25)
        q3  = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        df[col] = df[col].clip(lower, upper)

    return df


# ── Feature engineering ───────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features that add predictive signal:
      - Price buckets
      - Discount flag
      - High delivery risk flag
      - Return history flag
      - Text length of review
    """
    df = df.copy()

    # Price bucket (low / mid / high)
    df["Price_Bucket"] = pd.cut(
        df["Price"],
        bins=[0, 999, 4999, 100000],
        labels=["Low", "Mid", "High"]
    ).astype(str)

    # Binary: large discount (>= 40 %)
    df["High_Discount"] = (df["Discount_Percent"] >= 40).astype(int)

    # Binary: long delivery (> 7 days)
    df["Long_Delivery"] = (df["Delivery_Time_Days"] > 7).astype(int)

    # Binary: repeat returner (>= 3 previous returns)
    df["Repeat_Returner"] = (df["Previous_Returns"] >= 3).astype(int)

    # Review text length (character count before cleaning)
    df["Review_Length"] = df["Review_Text"].apply(
        lambda x: len(str(x)) if isinstance(x, str) else 0
    )

    return df


# ── Encoding ──────────────────────────────────────────────────────────────────

# Columns to one-hot encode
OHE_COLS = ["Gender", "Category", "Payment_Method",
            "Season", "Product_Size", "Price_Bucket"]

# Columns to label-encode (high-cardinality or ordinal-like)
LE_COLS  = ["Brand", "Review_Sentiment"]


def encode_features(df: pd.DataFrame,
                    le_dict: dict = None,
                    fit: bool = True):
    
    df = df.copy()

    # ── Label encoding ────────────────────────────────────────────────────────
    if le_dict is None:
        le_dict = {}

    for col in LE_COLS:
        if col not in df.columns:
            continue
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            le_dict[col] = le
        else:
            le = le_dict.get(col)
            if le is not None:
                # Handle unseen labels gracefully
                known = set(le.classes_)
                df[col] = df[col].astype(str).apply(
                    lambda x: x if x in known else le.classes_[0]
                )
                df[col] = le.transform(df[col])

    # ── One-hot encoding ──────────────────────────────────────────────────────
    ohe_present = [c for c in OHE_COLS if c in df.columns]
    df = pd.get_dummies(df, columns=ohe_present, drop_first=False)

    return df, le_dict


# ── Full pipeline ─────────────────────────────────────────────────────────────

# Columns to drop before model training
DROP_COLS = ["Customer_ID", "Order_ID", "Review_Text", "Return_Label"]

# TF-IDF settings
TFIDF_MAX_FEATURES = 50


def build_feature_matrix(df: pd.DataFrame,
                          tfidf: TfidfVectorizer = None,
                          scaler: StandardScaler = None,
                          le_dict: dict = None,
                          fit: bool = True,
                          train_columns: list = None):
   
    # 1. Missing value handling
    df = handle_missing_values(df)

    # 2. Outlier treatment
    df = treat_outliers(df)

    # 3. Feature engineering
    df = engineer_features(df)

    # 4. Clean review text
    df["Review_Clean"] = df["Review_Text"].apply(clean_text)

    # 5. TF-IDF on cleaned reviews
    if fit:
        tfidf = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES,
                                ngram_range=(1, 2))
        tfidf_matrix = tfidf.fit_transform(df["Review_Clean"]).toarray()
    else:
        tfidf_matrix = tfidf.transform(df["Review_Clean"]).toarray()

    tfidf_cols = [f"tfidf_{f}" for f in tfidf.get_feature_names_out()]
    tfidf_df   = pd.DataFrame(tfidf_matrix,
                              columns=tfidf_cols,
                              index=df.index)

    # 6. Encode categorical features
    df, le_dict = encode_features(df, le_dict=le_dict, fit=fit)

    # 7. Drop columns not needed for the model
    drop_present = [c for c in DROP_COLS + ["Review_Clean"] if c in df.columns]
    df.drop(columns=drop_present, inplace=True)

    # 8. Merge TF-IDF features
    df = pd.concat([df.reset_index(drop=True),
                    tfidf_df.reset_index(drop=True)], axis=1)

    # 9. Align columns with training schema (inference only)
    if not fit and train_columns is not None:
        for col in train_columns:
            if col not in df.columns:
                df[col] = 0  # fill unseen one-hot columns with 0
        df = df[train_columns]  # keep only training columns in same order

    # Final safety net: fill any remaining NaNs
    df = df.fillna(0)

    # 10. Scale numeric features
    if fit:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        scaler = StandardScaler()
        df[num_cols] = scaler.fit_transform(df[num_cols])
        train_columns = df.columns.tolist()
    else:
        # Use only the columns the scaler was fitted on
        num_cols = [c for c in scaler.feature_names_in_ if c in df.columns]
        df[num_cols] = scaler.transform(df[num_cols])

    return df, tfidf, scaler, le_dict, train_columns
