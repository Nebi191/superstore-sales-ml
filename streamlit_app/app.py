import streamlit as st

st.set_page_config(
    page_title='Superstore ML series',
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 Superstore ML Series")
st.markdown('4 machine learning projects, one dataset, 4 different ML paradigms.')

st.markdown('## Project Summary')

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("📈 Project 1: Forecasting", "RMSE: 4,878", "Beat Prophet by 24%")

with c2:
    st.metric("👥 Project 2: Churn", "ROC-AUC: 0.84", "Recall: 0.82")

with c3:
    st.metric("📊 Project 3: Category", "Tech R²: 0.72", "XGBoost won")

with c4:
    st.metric("🚨 Project 4: Anomaly", "489 anomalies", "ROC-AUC: 0.9995")


st.markdown('---')
st.markdown('## 🗂️ Projects')

st.markdown("""
            **Navigate using sidebar** to explore each project in detail -- predictions, SHAP analysis, and model comparisons.""")


col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    ### 📈 Project 1 — Time Series Forecasting
    Weekly sales prediction using LightGBM, benchmarked against Prophet.
    Key finding: weekly aggregation solved monthly overfitting.
    """)
    
    st.markdown("""
    ### 📊 Project 3 — Category-Level Forecasting
    Separate models per category. `total_sales` as cross-category 
    context feature improved Technology R² from 0.36 to 0.60.
    """)


with col2:
    st.markdown("""
    ### 👥 Project 2 — Customer Segmentation + Churn
    RFM + KMeans segmentation, LightGBM churn classifier.
    4 segments: Champions, Loyal, At Risk, Lost.
    """)
    
    st.markdown("""
    ### 🚨 Project 4 — Anomaly Detection
    Isolation Forest + LightGBM explainer. High Sales + fast 
    shipping = fraud signal, concentrated in Furniture/Technology.
    """)