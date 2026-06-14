import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Anomaly", page_icon="🚨", layout="wide")

st.title("🚨 Project 4 — Anomaly Detection")

@st.cache_resource
def load_model():
    return joblib.load('../data/anomaly_model.pkl')

@st.cache_data
def load_data():
    df = pd.read_csv("../data/anomaly_labeled.csv")
    X_train = joblib.load("../data/X_train_anomaly.pkl")
    X_test = joblib.load("../data/X_test_anomaly.pkl")
    return df, X_train, X_test

model = load_model()
df, X_train, X_test = load_data()

FEATURE_COLS = X_train.columns.tolist()

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Anomalies Found", "489", "5% of orders")

with c2:
    st.metric("ROC-AUC", "0.9995", "LightGBM explainer")

with c3:
    st.metric("Avg Normal Sales", "$158", "")

with c4:
    st.metric("Avg Anomaly Sales", "$1,622", "10x higher")

st.markdown("---")


tab1, tab2, tab3 = st.tabs([
    "🔍 Live Check",
    "📊 Anomaly Patterns",
    "🧠 SHAP Analysis"
])


with tab1:
    col_in, col_out = st.columns([1.2, 1])

    with col_in:
        st.markdown('**Order details')

        sales = st.slider('Sales amount ($)', 0, 25000, 500, 50, format='½%d')
        ship_days = st.slider('Shipping days', 0, 7, 4, 1)
        
        category = st.selectbox("Category", ["Furniture", "Office Supplies", "Technology"])
        region = st.selectbox("Region", ["Central", "East", "South", "West"])
        segment = st.selectbox("Segment", ["Consumer", "Corporate", "Home Office"])
        ship_mode = st.selectbox("Ship Mode", ["First Class", "Same Day", "Second Class", "Standard Class"])

    with col_out:
        
        cat_map = dict(zip(df['Category'].unique(), df['Category_enc'].unique()))
        region_map = dict(zip(df['Region'].unique(), df['Region_enc'].unique()))
        segment_map = dict(zip(df['Segment'].unique(), df['Segment_enc'].unique()))
        ship_map = dict(zip(df['Ship Mode'].unique(), df['Ship Mode_enc'].unique()))

        X_input = pd.DataFrame([[
            sales, ship_days,
            cat_map[category], region_map[region],
            segment_map[segment], ship_map[ship_mode]
        ]], columns=FEATURE_COLS)

        anomaly_prob = model.predict_proba(X_input)[0][1]

        risk_color = "#dc3545" if anomaly_prob >= 0.5 else "#2d9e6b"
        risk_label = "🔴 Anomaly detected" if anomaly_prob >= 0.5 else "🟢 Normal order"

        st.markdown(f"""
        <div style="background:#f8f9fa; border:1px solid #e9ecef;
                    border-radius:12px; padding:24px; text-align:center; margin-top:12px;">
            <div style="font-size:13px;color:#6c757d;margin-bottom:8px">
                Anomaly probability
            </div>
            <div style="font-size:42px;font-weight:700;color:{risk_color}">
                {anomaly_prob:.1%}
            </div>
            <div style="font-size:13px;margin-top:10px;color:{risk_color}">
                {risk_label}
            </div>
        </div>
        """, unsafe_allow_html=True)


with tab2:
    st.markdown("**Normal vs Anomaly — Sales & Shipping patterns**")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].scatter(range(len(df[df['anomaly']==1])),
                    df[df['anomaly']==1]['Sales'],
                    alpha=0.3, s=5, color='#378ADD', label='Normal')
    axes[0].scatter(range(len(df[df['anomaly']==-1])),
                    df[df['anomaly']==-1]['Sales'],
                    alpha=0.6, s=10, color='#D85A30', label='Anomaly')
    axes[0].set_title('Sales — Normal vs Anomaly')
    axes[0].set_ylabel('Sales ($)')
    axes[0].legend()
    axes[0].spines[['top', 'right']].set_visible(False)

    axes[1].hist(df[df['anomaly']==1]['Ship_Days'],
                 bins=8, alpha=0.6, color='#378ADD', label='Normal')
    axes[1].hist(df[df['anomaly']==1]['Ship_Days'],
                 bins=8, alpha=0.6, color='#D85A30', label='Anomaly')
    axes[1].set_title('Ship Days - Normal vs Anomaly')
    axes[1].set_xlabel('Days')
    axes[1].legend()
    axes[1].spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown('<br>', unsafe_allow_html=True)
    st.markdown('**Anomaly concentratiion by category**')
    cat_dist = df[df['anomaly']==-1]['Category'].value_counts()
    st.bar_chart(cat_dist)

with tab3:
    st.markdown("**SHAP — feature importance analysis**")

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_train)

    col_s1, col_s2 = st.columns(2)

    with col_s1:
        st.markdown("**Bar plot — mean absolute impact**")
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        mean_shap = np.abs(shap_vals).mean(axis=0)
        idx = np.argsort(mean_shap)
        ax1.barh([FEATURE_COLS[i] for i in idx], mean_shap[idx],
                 color='#1D9E75', height=0.6)
        ax1.set_xlabel('mean(|SHAP|)', fontsize=10)
        ax1.tick_params(labelsize=9)
        ax1.spines[['top', 'right']].set_visible(False)
        fig1.tight_layout()
        st.pyplot(fig1)
        plt.close()

    with col_s2:
        st.markdown("**Beeswarm — value distribution**")
        fig2 = plt.figure(figsize=(6, 4))
        shap.summary_plot(shap_vals, X_train, feature_names=FEATURE_COLS,
                          plot_type='dot', show=False)
        fig2 = plt.gcf()
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close()
    st.markdown("<br>", unsafe_allow_html=True)
    st.info("""
    **Finding:** `Region` and `Sales` dominate the model's decisions. High Sales
    values show a strong positive SHAP impact (anomaly signal), while certain
    region/category combinations are inherently sparse in feature space and
    trigger easy isolation by the model — `Ship_Days` ranks lowest, though
    fast shipping still contributes to the anomaly signal.
    """)