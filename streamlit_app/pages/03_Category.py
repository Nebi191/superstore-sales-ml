import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="Category", page_icon="📊", layout="wide")

st.title("📊 Project 3 — Category-Level Forecasting")

CATEGORIES = ['furniture', 'office_supplies', 'technology']
CATEGORY_NAMES = {'furniture': 'Furniture', 'office_supplies': 'Office Supplies', 'technology': 'Technology'}
MODEL_FILES = {
    'furniture': 'furniture_model.pkl',  # LightGBM
    'office_supplies': 'office_supplies_xgb_model.pkl',  # XGBoost
    'technology': 'technology_xgb_model.pkl'  # XGBoost
}

MODEL_TYPE = {'furniture': 'LightGBM', 'office_supplies': 'XGBoost', 'technology': 'XGBoost'}

@st.cache_resource
def load_models():
    models = {}
    for cat in CATEGORIES:
        models[cat] = joblib.load(f"../data/{MODEL_FILES[cat]}")
    return models

@st.cache_data
def load_data():
    data = {}
    for cat in CATEGORIES:
        data[cat] = {
            'X_train': joblib.load(f'../data/{cat}_X_train.pkl'),
            'X_test': joblib.load(f'../data/{cat}_X_test.pkl'),
            'y_test': joblib.load(f'../data/{cat}_y_test.pkl'),
        }
    return data
models = load_models()
data = load_data()

st.markdown('---')

c1, c2, c3 = st.columns(3)

with c1:
    st.metric("Furniture R²", "0.54", "XGBoost")
with c2:
    st.metric("Office Supplies R²", "0.52", "XGBoost")
with c3:
    st.metric("Technology R²", "0.72", "XGBoost — best")

st.markdown('---')

selected_cat = st.selectbox(
    'Select category',
    CATEGORIES,
    format_func=lambda x: CATEGORY_NAMES[x]
)

st.markdown(f'### Showing: **{CATEGORY_NAMES[selected_cat]}**')

tab1, tab2, tab3 = st.tabs([
    "📊 Actual vs Predicted",
    "🧠 SHAP Analysis",
    "🏆 All Categories Comparison"
])


with tab1:
    model   = models[selected_cat]
    X_test  = data[selected_cat]['X_test']
    y_test  = data[selected_cat]['y_test']

    y_pred = model.predict(X_test)
    residuals = y_test.values - y_pred

    fig, axes = plt.subplots(2, 1, figsize=(12, 7))

    axes[0].plot(y_test.index, y_test.values, label="Actual",
                 color="#1a73e8", linewidth=1.5, marker="o", markersize=3)
    axes[0].plot(y_test.index, y_pred, label="Predicted",
                 color="#ea4335", linewidth=1.5, linestyle="--", marker="x", markersize=4)
    axes[0].set_title(f"{CATEGORY_NAMES[selected_cat]} — Actual vs Predicted (2018)", fontsize=12)
    axes[0].set_ylabel("Sales ($)")
    axes[0].legend(fontsize=10)
    axes[0].spines[['top', 'right']].set_visible(False)

    colors = ["#2d9e6b" if r >= 0 else "#dc3545" for r in residuals]
    axes[1].bar(range(len(residuals)), residuals, color=colors, alpha=0.7)
    axes[1].axhline(0, color="black", linewidth=0.8, linestyle="--")
    axes[1].set_title("Residuals (Actual − Predicted)", fontsize=12)
    axes[1].set_ylabel("Error ($)")
    axes[1].set_xlabel("Week")
    axes[1].spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close()

    e1, e2, e3 = st.columns(3)
    e1.metric("MAE", f"${np.mean(np.abs(residuals)):,.0f}")
    e2.metric("Max overshoot", f"${np.max(residuals):,.0f}")
    e3.metric("Max undershoot", f"${np.min(residuals):,.0f}")


with tab2:
    model = models[selected_cat]
    X_train = data[selected_cat]['X_train']
    FEATURE_COLS = X_train.columns.tolist()

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_train)

    col_s1, col_s2 = st.columns(2)

    with col_s1:
        st.markdown(f"**{CATEGORY_NAMES[selected_cat]} — Bar plot**")
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        mean_shap = np.abs(shap_vals).mean(axis=0)
        idx = np.argsort(mean_shap)
        ax1.barh([FEATURE_COLS[i] for i in idx], mean_shap[idx], color='#1D9E75', height=0.6)
        ax1.tick_params(labelsize=9)
        ax1.spines[['top', 'right']].set_visible(False)
        fig1.tight_layout()
        st.pyplot(fig1)
        plt.close()

    with col_s2:
        st.markdown(f"**{CATEGORY_NAMES[selected_cat]} — Beeswarm**")
        fig2 = plt.figure(figsize=(6, 4))
        shap.summary_plot(shap_vals, X_train, feature_names=FEATURE_COLS,
                          plot_type='dot', show=False)
        fig2 = plt.gcf()
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close()
    st.info(f"**Finding for {CATEGORY_NAMES[selected_cat]}:** `total_sales` is the dominant feature — overall store momentum signals category-level demand.")

with tab3:
    st.markdown('**Final results across al categories**')

    comparison = pd.DataFrame({
    "Category": ["Furniture", "Office Supplies", "Technology"],
    "Algorithm": ["LightGBM", "XGBoost", "XGBoost"],
    "Test RMSE": [1955, 2004, 2259],
    "Test R²": [0.55, 0.52, 0.72],
})
    
    st.dataframe(comparison, use_container_width=True, hide_index=True)

    st.markdown('<br>', unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    cats = ['Furniture', 'Office Supplies', 'Technology']
    r2s = [0.54, 0.52, 0.72]
    colors = ["#378ADD", "#1D9E75", "#D85A30"]
    bars = ax.bar(cats, r2s, color=colors, width=0.5)
    for bar, val in zip(bars, r2s):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.2f}', ha='center', va='bottom', fontsize=11, fontweight='500')
    ax.set_ylabel("Test R²", fontsize=11)
    ax.set_title("Test R² by Category", fontsize=12)
    ax.set_ylim(0, 0.85)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("""
    **Key finding:** Adding `total_sales` as a cross-category context feature
    improved Technology R² from 0.36 to 0.60 — the biggest single-feature gain
    across the entire series. All three categories ultimately performed best
    with XGBoost, whose level-wise tree growth handled volatile weekly series
    better than LightGBM's leaf-wise approach.
    """)