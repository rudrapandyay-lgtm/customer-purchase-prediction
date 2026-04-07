"""
app.py — The Streamlit web app.
Run with:  streamlit run app.py
"""

import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Purchase Predictor",
    page_icon="🛒",
    layout="wide"
)

# ── Load model ────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model', 'model.pkl')

@st.cache_resource
def load_model():
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)

try:
    model = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🛒 Customer Purchase Prediction")
st.markdown(
    "This app predicts whether a website visitor will **make a purchase** "
    "based on their browsing behaviour."
)
st.markdown("---")

if not model_loaded:
    st.error(
        "⚠️ Model not found! Please run `python src/train.py` first to train and save the model."
    )
    st.stop()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Data Explorer", "ℹ️ About"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Prediction
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Enter Visitor Information")
    st.markdown("Adjust the sliders and dropdowns, then click **Predict**.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**📄 Page Metrics**")
        administrative        = st.slider("Administrative Pages Visited",     0, 30, 2)
        administrative_dur    = st.slider("Time on Administrative Pages (s)", 0.0, 3000.0, 80.0)
        informational         = st.slider("Informational Pages Visited",      0, 30, 1)
        informational_dur     = st.slider("Time on Informational Pages (s)",  0.0, 2500.0, 30.0)
        product_related       = st.slider("Product Pages Visited",            0, 700, 20)
        product_related_dur   = st.slider("Time on Product Pages (s)",        0.0, 63000.0, 1200.0)

    with col2:
        st.markdown("**📈 Behaviour Metrics**")
        bounce_rate    = st.slider("Bounce Rate",            0.0, 0.20, 0.02, step=0.001, format="%.3f")
        exit_rate      = st.slider("Exit Rate",              0.0, 0.20, 0.04, step=0.001, format="%.3f")
        page_value     = st.slider("Page Value",             0.0, 400.0, 10.0)
        special_day    = st.slider("Special Day Proximity",  0.0, 1.0,   0.0, step=0.1)

    with col3:
        st.markdown("**👤 Visitor Details**")
        month_map    = {"Jan":0,"Feb":1,"Mar":2,"Apr":3,"May":4,"Jun":5,
                        "Jul":6,"Aug":7,"Sep":8,"Oct":9,"Nov":10,"Dec":11}
        month        = st.selectbox("Month", list(month_map.keys()), index=4)
        month_enc    = month_map[month]

        os_val       = st.selectbox("Operating System",  [1, 2, 3, 4, 5, 6, 7, 8], index=1)
        browser_val  = st.selectbox("Browser",           [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], index=1)
        region_val   = st.selectbox("Region",            [1, 2, 3, 4, 5, 6, 7, 8, 9], index=0)
        traffic_val  = st.selectbox("Traffic Type",      list(range(1, 21)), index=1)

        visitor_map  = {"Returning Visitor": 1, "New Visitor": 0, "Other": 2}
        visitor_type = st.selectbox("Visitor Type", list(visitor_map.keys()))
        visitor_enc  = visitor_map[visitor_type]

        weekend      = st.selectbox("Is it a Weekend?", ["No", "Yes"])
        weekend_enc  = 1 if weekend == "Yes" else 0

    # ── Predict button ────────────────────────────────────────────────────────
    st.markdown("---")
    if st.button("🔮 Predict Purchase Intent", use_container_width=True, type="primary"):
        features = np.array([[
            administrative, administrative_dur,
            informational, informational_dur,
            product_related, product_related_dur,
            bounce_rate, exit_rate, page_value, special_day,
            month_enc, os_val, browser_val, region_val,
            traffic_val, visitor_enc, weekend_enc
        ]])

        prediction   = model.predict(features)[0]
        probability  = model.predict_proba(features)[0]

        st.markdown("### 🎯 Result")
        res_col1, res_col2 = st.columns(2)

        with res_col1:
            if prediction == 1:
                st.success("✅ **This visitor is LIKELY to purchase!**")
            else:
                st.warning("❌ **This visitor is NOT likely to purchase.**")

        with res_col2:
            st.metric("Purchase Probability",    f"{probability[1]*100:.1f}%")
            st.metric("No-Purchase Probability", f"{probability[0]*100:.1f}%")

        # Probability bar
        fig, ax = plt.subplots(figsize=(6, 1.5))
        ax.barh(["No Purchase", "Purchase"], [probability[0], probability[1]],
                color=["#f87171", "#34d399"])
        ax.set_xlim(0, 1)
        ax.set_xlabel("Probability")
        ax.set_title("Prediction Confidence")
        st.pyplot(fig)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Data Explorer
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'online_shoppers.csv')

    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        st.subheader("📋 Dataset Preview")
        st.dataframe(df.head(20), use_container_width=True)

        st.subheader("📊 Purchase vs No Purchase")
        fig2, ax2 = plt.subplots()
        df['Revenue'].value_counts().plot(
            kind='bar', ax=ax2, color=["#f87171", "#34d399"],
            edgecolor='white'
        )
        ax2.set_xticklabels(["No Purchase", "Purchase"], rotation=0)
        ax2.set_ylabel("Count")
        st.pyplot(fig2)

        st.subheader("📈 Correlation Heatmap")
        df_enc = df.copy()
        from sklearn.preprocessing import LabelEncoder
        for col in ['Month', 'VisitorType']:
            df_enc[col] = LabelEncoder().fit_transform(df_enc[col].astype(str))
        df_enc['Weekend'] = LabelEncoder().fit_transform(df_enc['Weekend'].astype(str))
        df_enc['Revenue'] = LabelEncoder().fit_transform(df_enc['Revenue'].astype(str))
        fig3, ax3 = plt.subplots(figsize=(12, 8))
        sns.heatmap(df_enc.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax3)
        st.pyplot(fig3)
    else:
        st.info("📂 Place `online_shoppers.csv` in the `data/` folder to explore the dataset here.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — About
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("ℹ️ About This Project")
    st.markdown("""
    ### Customer Purchase Prediction

    **Goal:** Predict whether an online shopper will make a purchase based on their browsing session data.

    **Dataset:** Online Shoppers Intention Dataset (Kaggle)

    **Model:** Random Forest Classifier
    - Ensemble of 100 decision trees
    - Handles both numerical and categorical features
    - Robust to overfitting

    **Tech Stack:**
    - 🐍 Python
    - 📊 Pandas, NumPy
    - 🤖 Scikit-learn
    - 🖥️ Streamlit
    - 📉 Matplotlib, Seaborn

    **How to run:**
    ```bash
    # Step 1 – Install dependencies
    pip install -r requirements.txt

    # Step 2 – Train the model
    python src/train.py

    # Step 3 – Launch the app
    streamlit run app.py
    ```
    """)
