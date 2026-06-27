import io
import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import shap
import streamlit as st
import joblib

from predict import predict_single, predict_batch, MODEL, TRAIN_COLUMNS

warnings.filterwarnings("ignore")

# Use dark template for Plotly charts
px.defaults.template = "plotly_dark"

# Page config
st.set_page_config(
    page_title="Return Risk Predictor",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Modern dark theme CSS + Material symbols
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap" rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined" rel="stylesheet" />
<style>
    :root{
        --bg:#0b1020;
        --card:#0f1724aa;
        --glass:#11182755;
        --muted:#9aa4b2;
        --accent:#6C63FF;
        --accent-2:#3ECFCF;
        --surface:#0f1724;
        --glass-border: rgba(255,255,255,0.04);
    }
    html,body,#root, .appview-container .main {
        background: linear-gradient(180deg, var(--bg) 0%, #071022 100%) !important;
        color: #e6eef8;
        font-family: Inter, system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial;
    }
    .material-symbols-outlined{ font-variation-settings: 'FILL' 1, 'wght' 600; vertical-align: middle; }

    /* Header */
    .main-hero{
        background: linear-gradient(90deg, rgba(108,99,255,0.12), rgba(62,207,207,0.08));
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 18px;
        display:flex; align-items:center; gap:18px;
        border: 1px solid var(--glass-border);
    }
    .hero-title{ font-size:20px; font-weight:700; margin:0; }
    .hero-sub{ color:var(--muted); margin:0; font-size:13px }

    /* Sidebar */
    section[data-testid="stSidebar"]{ background: linear-gradient(180deg,#071022,#081327); border-right:1px solid rgba(255,255,255,0.03); }
    .nav-item{ display:flex; align-items:center; gap:10px; padding:10px 12px; border-radius:8px; margin-bottom:6px; cursor:pointer; }
    .nav-item:hover{ background:linear-gradient(90deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01)); }
    .nav-active{ background: linear-gradient(90deg, var(--accent)22, transparent); box-shadow: 0 6px 24px rgba(108,99,255,0.06); }
    .nav-label{ font-weight:600; color:#e6eef8 }
    .nav-muted{ font-size:12px; color:var(--muted) }

    /* Metric cards (glass) */
    .kpi-grid{ display:flex; gap:14px; margin-bottom:14px }
    .kpi{ background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01)); border-radius:12px; padding:14px; flex:1; border:1px solid var(--glass-border); backdrop-filter: blur(6px); }
    .kpi .value{ font-size:20px; font-weight:700; color:var(--accent) }
    .kpi .label{ color:var(--muted); font-size:12px }
    /* Backwards compatibility for older markup */
    .metric-card{ background: transparent; border-radius:10px; padding:12px; border:1px solid rgba(255,255,255,0.02); }
    .metric-card .value{ font-size:20px; font-weight:700; color:var(--accent) }
    .metric-card .label{ color:var(--muted); font-size:12px }

    /* Insight box style */
    .insight-box{ background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01)); border-left:4px solid var(--accent); padding:10px 12px; border-radius:8px; margin-bottom:8px; color:#e6eef8 }

    /* Cards and tables */
    .card{ background: var(--card); border-radius:12px; padding:12px; border:1px solid var(--glass-border); }
    .rounded{ border-radius:12px }

    /* Buttons */
    .stButton>button{ background: linear-gradient(90deg,var(--accent),var(--accent-2)); color:white; border:none; padding:8px 14px; border-radius:10px; font-weight:600 }

    /* File uploader modern */
    .uploader{ border:2px dashed rgba(255,255,255,0.04); padding:20px; border-radius:10px; text-align:center; color:var(--muted) }

    /* Risk blocks */
    .risk-high{ background:#2b0b0bcc; border:1px solid rgba(255,77,77,0.12); color:#ffb3b3; padding:10px; border-radius:10px; font-weight:700 }
    .risk-low{ background:#052614aa; border:1px solid rgba(0,204,102,0.08); color:#9ff3c9; padding:10px; border-radius:10px; font-weight:700 }

    /* Hover animations */
    .card:hover{ transform: translateY(-4px); transition: all 0.18s ease; }

    /* Small helpers */
    .muted{ color:var(--muted) }

</style>
""", unsafe_allow_html=True)

# App header
st.markdown(
    """
    <div class="main-hero">
      <div style="display:flex;align-items:center;gap:12px">
        <span class="material-symbols-outlined" style="font-size:36px;color:var(--accent)">analytics</span>
      </div>
      <div>
        <div class="hero-title">Return Risk Prediction — Dashboard</div>
        <div class="hero-sub">Professional analytics view · Dark theme · SHAP explainability</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar nav
with st.sidebar:
    st.markdown("<div style='display:flex;align-items:center;gap:10px;margin-bottom:8px'>"
                "<img src='https://img.icons8.com/ios-filled/50/6C63FF/box.png' width=36/>"
                "<div><div style='font-weight:700'>Return Risk</div><div style='font-size:12px;color:#9aa4b2'>v1.0</div></div></div>", unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio(
        "",
        ["Overview", "Single Prediction", "Batch Prediction", "Model Performance", "SHAP Explainability", "Business Insights"],
        index=0,
        label_visibility="collapsed",
    )
    st.markdown("---")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: Overview
# ═════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    # KPI row
    col1, col2, col3, col4 = st.columns(4)
    kpis = [
        ("5,000", "Training Records"),
        ("93",    "Features Used"),
        ("~66%",  "Model Accuracy"),
        ("~0.71", "ROC-AUC Score"),
    ]
    for col, (val, lbl) in zip([col1, col2, col3, col4], kpis):
        col.markdown(
            f'<div class="metric-card"><div class="value">{val}</div>'
            f'<div class="label">{lbl}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    col_l, col_r = st.columns([1.2, 1])

    with col_l:
        st.subheader("📌 Project Overview")
        st.markdown("""
This project predicts whether a purchased product will be returned based on:

- **Customer behaviour** — age, gender, purchase history, previous returns
- **Order information** — price, discount, delivery time, payment method
- **Product details** — category, brand, size, season, festival sale flag
- **Review analysis** — NLP pipeline (cleaning → lemmatization → TF-IDF) + sentiment label

**Pipeline at a glance**

1. Synthetic dataset of 5,000 e-commerce orders generated with realistic return logic
2. Missing value imputation → IQR outlier capping → feature engineering
3. Text preprocessing (NLTK): cleaning → stopword removal → lemmatization → TF-IDF
4. Three classifiers trained and compared: Logistic Regression, Random Forest, Gradient Boosting
5. Gradient Boosting selected as final model
6. SHAP used for prediction explainability
        """)

    with col_r:
        st.subheader("🏷️ Dataset Column Summary")
        col_info = {
            "Column": ["Age", "Category", "Price", "Discount %",
                       "Delivery Time", "Prev. Returns", "Review Text",
                       "Festival Sale", "Return Label"],
            "Type":   ["Numeric", "Categorical", "Numeric", "Numeric",
                       "Numeric", "Numeric", "Text",
                       "Binary", "Binary (Target)"],
        }
        st.dataframe(pd.DataFrame(col_info), use_container_width=True,
                     hide_index=True)

    st.markdown("---")
    st.subheader("📁 Sample Dataset")
    try:
        sample_df = pd.read_csv("data/return_risk_data.csv").head(10)
        st.dataframe(sample_df, use_container_width=True)
    except FileNotFoundError:
        st.warning("Run `python data/generate_data.py` first to create the dataset.")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: Single Prediction
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Single Prediction":
    st.subheader("🔍 Single Order Prediction")
    st.markdown("Fill in the order details below and click **Predict**.")

    with st.form("single_pred_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            age             = st.slider("Customer Age", 18, 70, 28)
            gender          = st.selectbox("Gender", ["Male", "Female", "Other"])
            category        = st.selectbox("Category", ["Electronics", "Clothing",
                                                         "Footwear", "Home & Kitchen",
                                                         "Books", "Beauty", "Toys", "Sports"])
            brand           = st.selectbox("Brand", ["Samsung", "Nike", "Puma", "Apple",
                                                      "Lenovo", "L'Oreal", "IKEA",
                                                      "Prestige", "Penguin", "Hamleys"])

        with c2:
            price           = st.number_input("Price (₹)", 199, 9999, 1499)
            discount        = st.slider("Discount (%)", 0, 70, 10)
            delivery_time   = st.slider("Delivery Time (days)", 1, 15, 4)
            previous_returns = st.slider("Previous Returns", 0, 5, 0)

        with c3:
            customer_rating = st.slider("Customer Rating", 1, 5, 4)
            seller_rating   = st.slider("Seller Rating", 2.5, 5.0, 4.0, 0.1)
            payment_method  = st.selectbox("Payment Method",
                                           ["Credit Card", "Debit Card",
                                            "UPI", "Net Banking", "COD"])
            product_size    = st.selectbox("Product Size",
                                           ["XS", "S", "M", "L", "XL", "XXL", "N/A"])
            season          = st.selectbox("Season",
                                           ["Summer", "Winter", "Monsoon", "Autumn"])
            festival_sale   = st.selectbox("Festival Sale", ["No", "Yes"])
            review_text     = st.text_area("Review Text",
                                           "Good product, delivered on time.",
                                           height=80)
            review_sentiment = st.selectbox("Review Sentiment",
                                            ["Positive", "Neutral", "Negative"])

        submitted = st.form_submit_button("🚀 Predict Return Risk")

    if submitted:
        row = {
            "Customer_ID":      "CUST_DEMO",
            "Order_ID":         "ORD_DEMO",
            "Age":              age,
            "Gender":           gender,
            "Category":         category,
            "Brand":            brand,
            "Price":            price,
            "Discount_Percent": discount,
            "Delivery_Time_Days": delivery_time,
            "Previous_Returns": previous_returns,
            "Customer_Rating":  customer_rating,
            "Review_Text":      review_text,
            "Review_Sentiment": review_sentiment,
            "Seller_Rating":    seller_rating,
            "Payment_Method":   payment_method,
            "Product_Size":     product_size,
            "Season":           season,
            "Festival_Sale":    int(festival_sale == "Yes"),
        }

        with st.spinner("Running prediction …"):
            label, probability, shap_vals, feature_names = predict_single(row)

        st.markdown("---")
        r_col1, r_col2, r_col3 = st.columns([1, 1, 2])

        with r_col1:
            if label == 1:
                st.markdown(
                    '<div class="risk-high">⚠️ HIGH RETURN RISK</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="risk-low">✅ LOW RETURN RISK</div>',
                    unsafe_allow_html=True,
                )

        with r_col2:
            # Gauge-style probability display
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(probability * 100, 1),
                title={"text": "Return Probability (%)"},
                gauge={
                    "axis":  {"range": [0, 100]},
                    "bar":   {"color": "#6C63FF"},
                    "steps": [
                        {"range": [0,  40],  "color": "#d4edda"},
                        {"range": [40, 65],  "color": "#fff3cd"},
                        {"range": [65, 100], "color": "#f8d7da"},
                    ],
                    "threshold": {
                        "line":  {"color": "red", "width": 3},
                        "thickness": 0.75,
                        "value": 70,
                    },
                },
            ))
            fig.update_layout(height=220, margin=dict(t=30, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)

        with r_col3:
            st.markdown("#### 🔎 Top Drivers (SHAP)")
            shap_series = pd.Series(shap_vals, index=feature_names)
            top_pos = shap_series.nlargest(5)
            top_neg = shap_series.nsmallest(5)
            top_features = pd.concat([top_pos, top_neg]).sort_values()

            fig_shap = px.bar(
                x=top_features.values,
                y=top_features.index,
                orientation="h",
                color=top_features.values,
                color_continuous_scale=["#00cc66", "#ffffff", "#ff4d4d"],
                labels={"x": "SHAP Value", "y": "Feature"},
                title="Feature contribution to this prediction",
            )
            fig_shap.update_layout(height=300, coloraxis_showscale=False,
                                   margin=dict(t=35, b=5))
            st.plotly_chart(fig_shap, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: Batch Prediction
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Batch Prediction":
    st.subheader("Batch Prediction — CSV Upload")
    st.markdown(
        "Upload a CSV with the same columns as the training data (without `Return_Label`). "
        "The app will append predictions and let you download the result."
    )

    st.markdown("<div class='uploader'>", unsafe_allow_html=True)
    uploaded = st.file_uploader("", type=["csv"], help="Drag & drop or click to upload CSV")
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded:
        df_upload = pd.read_csv(uploaded)
        st.write(f"**Uploaded:** {df_upload.shape[0]} rows × {df_upload.shape[1]} columns")
        st.dataframe(df_upload.head(5), use_container_width=True)

        if st.button("Run Batch Prediction"):
            with st.spinner("Predicting …"):
                result_df = predict_batch(df_upload)

            st.success(f"Done! Predicted {len(result_df)} records.")

            # Summary metrics
            n_return    = result_df["Return_Label"].sum()
            n_no_return = len(result_df) - n_return
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Total Orders",    len(result_df))
            mc2.metric("Predicted Returns", int(n_return))
            mc3.metric("Return Rate",
                       f"{n_return/len(result_df):.1%}")

            # Return distribution chart
            dist_fig = px.histogram(
                result_df, x="Return_Probability", nbins=30,
                color="Return_Label",
                color_discrete_map={0: "#00cc66", 1: "#ff4d4d"},
                labels={"Return_Probability": "Return Probability",
                        "Return_Label": "Predicted Label"},
                title="Distribution of Return Probabilities",
            )
            st.plotly_chart(dist_fig, use_container_width=True)

            # Download button
            csv_bytes = result_df.to_csv(index=False).encode()
            st.download_button(
                "⬇️ Download Predictions CSV",
                data=csv_bytes,
                file_name="return_predictions.csv",
                mime="text/csv",
            )
            st.dataframe(result_df.head(20), use_container_width=True)

    else:
        st.info("No file uploaded yet. You can use the generated dataset from `data/return_risk_data.csv`.")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: Model Performance
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Model Performance":
    st.subheader("📊 Model Performance & Comparison")

    try:
        comp_df = pd.read_csv("models/model_comparison.csv")

        # Comparison table
        st.markdown("#### Model Comparison Table")
        st.dataframe(
            comp_df.style.highlight_max(
                subset=["Accuracy", "F1 Score", "ROC-AUC"],
                color="#d4edda",
            ).format(precision=4),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("---")
        # Bar chart comparison
        fig = px.bar(
            comp_df.melt(id_vars="Model",
                         value_vars=["Accuracy", "Precision", "Recall",
                                     "F1 Score", "ROC-AUC"]),
            x="Model", y="value", color="variable", barmode="group",
            title="Performance Metrics — All Models",
            labels={"value": "Score", "variable": "Metric"},
            color_discrete_sequence=px.colors.qualitative.Vivid,
        )
        fig.update_layout(yaxis_range=[0.5, 0.85])
        st.plotly_chart(fig, use_container_width=True)

    except FileNotFoundError:
        st.warning("Run `python train_model.py` to generate model metrics.")

    st.markdown("---")
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("#### ROC Curve")
        try:
            st.image("models/roc_curve.png", use_container_width=True)
        except FileNotFoundError:
            st.info("Train model first.")

    with col_r:
        st.markdown("#### Confusion Matrix (Gradient Boosting)")
        try:
            st.image("models/confusion_matrix.png", use_container_width=True)
        except FileNotFoundError:
            st.info("Train model first.")

    st.markdown("---")
    st.markdown("#### Top 20 Feature Importances (Gradient Boosting)")
    try:
        st.image("models/feature_importance.png", use_container_width=True)
    except FileNotFoundError:
        st.info("Train model first.")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: SHAP Explainability
# ═════════════════════════════════════════════════════════════════════════════
elif page == "SHAP Explainability":
    st.subheader("🧠 SHAP — Model Explainability")

    st.markdown("""
SHAP (SHapley Additive exPlanations) tells us **how much each feature
contributed** to a specific prediction. Positive SHAP values push the
prediction toward "Return"; negative values push toward "No Return".
    """)

    tab1, tab2 = st.tabs(["Summary (Beeswarm)", "Feature Importance (Bar)"])

    with tab1:
        try:
            st.image("models/shap_summary.png", use_container_width=True)
            st.caption(
                "Each dot represents a single record. Colour = feature value "
                "(red = high, blue = low). Position on X-axis = impact on prediction."
            )
        except FileNotFoundError:
            st.info("Train model first.")

    with tab2:
        try:
            st.image("models/shap_bar.png", use_container_width=True)
            st.caption("Mean |SHAP value| across all test samples.")
        except FileNotFoundError:
            st.info("Train model first.")

    st.markdown("---")
    st.markdown("#### 🔍 SHAP Waterfall for a Single Sample")

    try:
        X_sample  = pd.read_csv("models/shap_sample.csv")
        explainer = joblib.load("models/shap_explainer.pkl")

        idx = st.slider("Select sample index", 0, len(X_sample) - 1, 0)
        row_sample = X_sample.iloc[[idx]]

        shap_vals_sample = explainer.shap_values(row_sample)

        fig_wf, ax_wf = plt.subplots(figsize=(10, 5))
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_vals_sample[0],
                base_values=explainer.expected_value,
                data=row_sample.values[0],
                feature_names=X_sample.columns.tolist(),
            ),
            max_display=15,
            show=False,
        )
        st.pyplot(fig_wf, use_container_width=True)
        plt.close()
    except FileNotFoundError:
        st.info("Train model first.")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: Business Insights
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Business Insights":
    st.subheader("💡 Business Insights")

    try:
        df = pd.read_csv("data/return_risk_data.csv")
    except FileNotFoundError:
        st.error("Dataset not found. Run `python data/generate_data.py` first.")
        st.stop()

    # ── Insight boxes ─────────────────────────────────────────────────────────
    insights = [
        "📦 Products with delivery times > 7 days have a significantly higher return rate.",
        "🔁 Customers with 3+ previous returns contribute disproportionately to overall returns.",
        "👗 Clothing & Footwear categories show the highest return rates due to sizing issues.",
        "🏷️ Orders with discounts above 40% are more likely to be returned (impulse purchases).",
        "💬 Negative review sentiment is the strongest single predictor of a return.",
        "💳 Cash-on-delivery orders show ~8% higher return probability than digital payments.",
        "🎉 Festival sale orders have a slightly elevated return risk, possibly due to rushed buying decisions.",
    ]
    for insight in insights:
        st.markdown(
            f'<div class="insight-box">{insight}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── Category-wise return analysis ─────────────────────────────────────────
    st.markdown("#### 📊 Category-wise Return Rate")
    cat_return = (
        df.groupby("Category")["Return_Label"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "Return_Rate", "count": "Orders"})
        .sort_values("Return_Rate", ascending=False)
    )
    cat_return["Return_Rate_Pct"] = (cat_return["Return_Rate"] * 100).round(1)

    fig_cat = px.bar(
        cat_return,
        x="Category", y="Return_Rate_Pct",
        color="Return_Rate_Pct",
        color_continuous_scale="RdYlGn_r",
        text="Return_Rate_Pct",
        labels={"Return_Rate_Pct": "Return Rate (%)"},
        title="Return Rate by Product Category",
    )
    fig_cat.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_cat.update_layout(coloraxis_showscale=False, yaxis_range=[0, 80])
    st.plotly_chart(fig_cat, use_container_width=True)

    # ── Delivery time vs return rate ──────────────────────────────────────────
    st.markdown("#### 🚚 Delivery Time vs Return Rate")
    del_return = (
        df.groupby("Delivery_Time_Days")["Return_Label"]
        .mean()
        .reset_index()
        .rename(columns={"Return_Label": "Return_Rate"})
    )
    fig_del = px.line(
        del_return, x="Delivery_Time_Days", y="Return_Rate",
        markers=True,
        labels={"Delivery_Time_Days": "Delivery Time (days)",
                "Return_Rate": "Return Rate"},
        title="Return Rate as Delivery Time Increases",
        color_discrete_sequence=["#6C63FF"],
    )
    fig_del.update_layout(yaxis_tickformat=".0%")
    st.plotly_chart(fig_del, use_container_width=True)

    # ── Previous returns vs risk ──────────────────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### 🔁 Previous Returns vs Risk")
        prev_ret = (
            df.groupby("Previous_Returns")["Return_Label"]
            .mean()
            .reset_index()
            .rename(columns={"Return_Label": "Return_Rate"})
        )
        fig_prev = px.bar(
            prev_ret,
            x="Previous_Returns", y="Return_Rate",
            color="Return_Rate",
            color_continuous_scale="Reds",
            labels={"Previous_Returns": "No. of Previous Returns",
                    "Return_Rate": "Return Rate"},
            title="How past returns predict future returns",
        )
        fig_prev.update_layout(yaxis_tickformat=".0%",
                               coloraxis_showscale=False)
        st.plotly_chart(fig_prev, use_container_width=True)

    with col_b:
        st.markdown("#### 💬 Sentiment vs Return Rate")
        sent_ret = (
            df.groupby("Review_Sentiment")["Return_Label"]
            .mean()
            .reset_index()
            .rename(columns={"Return_Label": "Return_Rate"})
        )
        colour_map = {"Positive": "#00cc66",
                      "Neutral":  "#f5a623",
                      "Negative": "#ff4d4d"}
        fig_sent = px.bar(
            sent_ret,
            x="Review_Sentiment", y="Return_Rate",
            color="Review_Sentiment",
            color_discrete_map=colour_map,
            labels={"Review_Sentiment": "Sentiment",
                    "Return_Rate": "Return Rate"},
            title="Sentiment vs Return Probability",
        )
        fig_sent.update_layout(yaxis_tickformat=".0%",
                               showlegend=False)
        st.plotly_chart(fig_sent, use_container_width=True)

    # ── Payment method ────────────────────────────────────────────────────────
    st.markdown("#### 💳 Payment Method vs Return Rate")
    pay_ret = (
        df.groupby("Payment_Method")["Return_Label"]
        .mean()
        .reset_index()
        .rename(columns={"Return_Label": "Return_Rate"})
        .sort_values("Return_Rate", ascending=False)
    )
    fig_pay = px.pie(
        pay_ret,
        names="Payment_Method",
        values="Return_Rate",
        title="Return Rate Share by Payment Method",
        color_discrete_sequence=px.colors.qualitative.Pastel,
    )
    st.plotly_chart(fig_pay, use_container_width=True)

    # ── Season & Festival ─────────────────────────────────────────────────────
    col_c, col_d = st.columns(2)

    with col_c:
        st.markdown("#### 🌤️ Seasonal Return Trends")
        season_ret = (
            df.groupby("Season")["Return_Label"]
            .mean()
            .reset_index()
            .rename(columns={"Return_Label": "Return_Rate"})
        )
        fig_season = px.bar(
            season_ret,
            x="Season", y="Return_Rate",
            color="Return_Rate",
            color_continuous_scale="Blues",
            labels={"Return_Rate": "Return Rate"},
            title="Return Rate by Season",
        )
        fig_season.update_layout(yaxis_tickformat=".0%",
                                 coloraxis_showscale=False)
        st.plotly_chart(fig_season, use_container_width=True)

    with col_d:
        st.markdown("#### 🎉 Festival Sale Impact")
        fest_ret = (
            df.groupby("Festival_Sale")["Return_Label"]
            .mean()
            .reset_index()
            .rename(columns={"Return_Label": "Return_Rate",
                             "Festival_Sale": "Festival_Sale_Flag"})
        )
        fest_ret["Label"] = fest_ret["Festival_Sale_Flag"].map(
            {0: "Regular Sale", 1: "Festival Sale"}
        )
        fig_fest = px.bar(
            fest_ret,
            x="Label", y="Return_Rate",
            color="Label",
            color_discrete_map={"Regular Sale":  "#3ECFCF",
                                "Festival Sale": "#6C63FF"},
            labels={"Return_Rate": "Return Rate", "Label": ""},
            title="Return Rate: Festival vs Regular Sale",
        )
        fig_fest.update_layout(yaxis_tickformat=".0%", showlegend=False)
        st.plotly_chart(fig_fest, use_container_width=True)
