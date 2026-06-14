import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title='Forecastig', page_icon='📈', layout='wide')

st.title("📈 Project 1 — Time Series Forecasting")

@st.cache_resource
def load_model():
    return joblib.load('../data/lgbm_weekly_model.pkl')

@st.cache_data
def load_data():
    return pd.read_csv('../data/weekly_features.csv', index_col=0, parse_dates=True)

@st.cache_data
def load_test():
    X_test = joblib.load('../data/X_test.pkl')
    y_test = joblib.load('../data/y_test.pkl')
    return X_test, y_test

model = load_model()
df = load_data()
X_test, y_test = load_test()

FEATURE_COLS = X_test.columns.tolist()


c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric('Prophet Baseline', '6,440', 'RMSE')

with c2:
    st.metric('LightGBM Test RMSE', '4,878', '24% better')

with c3:
    st.metric("Test R²", "0.58", "58% variance explained")

with c4:
    st.metric("Training Data", "146 rows", "weekly")



st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Live Prediction",
    "📊 Actual vs Predicted",
    "🧠 SHAP Analysis",
    "🏆 Model Comparison"
])

with tab1:
    col_in, col_out = st.columns([1.2, 1])

    with col_in:
        st.markdown("**Recent sales values**")
        lag_1  = st.slider("Last week (lag_1)",   0, 40000, 11000, 500, format="$%d")
        lag_2  = st.slider("2 weeks ago (lag_2)", 0, 40000, 11000, 500, format="$%d")
        lag_4  = st.slider("4 weeks ago (lag_4)", 0, 40000, 11000, 500, format="$%d")

        st.markdown("**Rolling statistics**")
        rm4    = st.slider("4-week rolling mean",  0, 40000, 11000, 500, format="$%d")
        rm12   = st.slider("12-week rolling mean", 0, 40000, 11000, 500, format="$%d")
        rstd4  = st.slider("4-week rolling std",   0, 12000, 5000, 250, format="$%d")

        st.markdown("**Time**")
        week   = st.slider("Week of year", 1, 52, 24, 1)
        year   = st.selectbox("Year", [2018, 2019, 2020], index=0)

    with col_out:
        X_input = pd.DataFrame([[lag_1, lag_2, lag_4, rm4, rm12, rstd4, week, year]],
                                columns=FEATURE_COLS)
        pred = model.predict(X_input)[0]

        season_note = ""
        if 44 <= week <= 48:
            season_note = "🔴 November — seasonal spike expected"
        elif week >= 49 or week <= 4:
            season_note = "🟡 Year-end / New Year period"
        else:
            season_note = "🟢 Normal period"

        st.markdown(f"""
        <div style="background:#f0fdf4; border:1px solid #bbf7d0;
                    border-radius:12px; padding:24px; text-align:center; margin-top:12px;">
            <div style="font-size:13px;color:#6c757d;margin-bottom:8px">
                Predicted weekly sales
            </div>
            <div style="font-size:42px;font-weight:700;color:#166534">
                ${pred:,.0f}
            </div>
            <div style="font-size:12px;color:#6c757d;margin-top:6px">
                ±$4,878 confidence interval
            </div>
            <div style="font-size:13px;margin-top:14px">{season_note}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<br>', unsafe_allow_html=True)
        st.markdown('**Feature importance for this prediction**')

        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_input)
        shap_df = pd.DataFrame({
            'Feature': FEATURE_COLS,
            'SHAP': np.abs(sv[0])
        }).sort_values('SHAP', ascending=True)

        fig, ax = plt.subplots(figsize=(5, 3))
        ax.barh(shap_df['Feature'], shap_df['SHAP'], color='#378ADD', height=0.6)
        ax.set_xlabel('SHAP value', fontsize=10)
        ax.tick_params(labelsize=9)
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    
with tab2:
    st.markdown('**2018 test set - actual vs predicted**')

    y_pred = model.predict(X_test)
    residuals = y_test.values - y_pred

    fig, axes = plt.subplots(2, 1, figsize=(12, 7))

    axes[0].plot(y_test.index, y_test.values, label='Actual',
                 color='#1a73e8', linewidth=1.5, marker='o', markersize=3)
    axes[0].plot(y_test.index, y_pred, label='Predicted',
                 color='#ea4335', linewidth=1.5, linestyle='--', marker='x', markersize=4)
    axes[0].set_title('Actual vs Predicted (2018)', fontsize=12)
    axes[0].set_ylabel('Sales ($)')
    axes[0].legend(fontsize=10)
    axes[0].spines[['top', 'right']].set_visible(False)

    colors = ['#2d9e6b' if r >= 0 else '#dc3545' for r in residuals]
    axes[1].bar(range(len(residuals)), residuals, color=colors, alpha=0.7)
    axes[1].axhline(0, color='black', linewidth=0.8, linestyle='--')
    axes[1].set_title('Residuals (Actual - Predicted)', fontsize=12)
    axes[1].set_ylabel('Error ($)')
    axes[1].set_xlabel('Week')
    axes[1].spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown('<br>', unsafe_allow_html=True)
    e1, e2, e3 = st.columns(3)
    e1.metric("Mean Absolute Error",  f"${np.mean(np.abs(residuals)):,.0f}")
    e2.metric('Max overshoot', f'${np.max(residuals):,.0f}')
    e3.metric('Max undershoot', f'${np.min(residuals):,.0f}')



with tab3:
    st.markdown("**SHAP — feature importance analysis**")

    X_train = joblib.load("../data/X_train.pkl")
    explainer_train = shap.TreeExplainer(model)
    shap_vals = explainer_train.shap_values(X_train)

    col_s1, col_s2 = st.columns(2)

    with col_s1:
        st.markdown("**Bar plot — mean absolute impact**")
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        mean_shap = np.abs(shap_vals).mean(axis=0)
        idx = np.argsort(mean_shap)
        ax1.barh([FEATURE_COLS[i] for i in idx], mean_shap[idx],
                 color="#1D9E75", height=0.6)
        ax1.set_xlabel("mean(|SHAP|)", fontsize=10)
        ax1.tick_params(labelsize=9)
        ax1.spines[['top', 'right']].set_visible(False)
        fig1.tight_layout()
        st.pyplot(fig1)
        plt.close()

    with col_s2:
        st.markdown("**Beeswarm — value distribution**")
        fig2 = plt.figure(figsize=(6, 4))
        shap.summary_plot(shap_vals, X_train, plot_type="dot", show=False)
        fig2 = plt.gcf()  # get current figure
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close()

    st.markdown("<br>", unsafe_allow_html=True)
    st.info("""
    **Finding:** `rolling_mean_4` is by far the most important feature — the
    model primarily looks at recent momentum. `lag_1` and `lag_2` form the
    second tier. `week` encodes seasonality (November weeks show high impact).
    `year` is least influential — `week` already captures most of the signal.
    """)








with tab4:
    st.markdown("**Model development process**")

    comparison = pd.DataFrame({
        "Model": [
            "Prophet (baseline)",
            "LightGBM — monthly, 31 rows",
            "LightGBM — weekly, manual",
            "LightGBM — weekly, GridSearch ✓",
        ],
        "Test RMSE": [6440, 18112, 4842, 4878],
        "Train R²": ["—", "0.9979", "0.9020", "0.7572"],
        "Test R²": ["—", "0.3471", "0.5876", "0.5814"],
        "Status": ["Baseline", "❌ Overfitting", "✅ Good", "✅ Final"]
    })

    st.dataframe(comparison, use_container_width=True, hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    models = ["Prophet", "LightGBM\nMonthly", "LightGBM\nWeekly", "LightGBM\nGridSearch"]
    rmses  = [6440, 18112, 4842, 4878]
    colors = ["#6c757d", "#dc3545", "#2d9e6b", "#1a73e8"]
    bars   = ax.bar(models, rmses, color=colors, width=0.5)
    ax.axhline(6440, color="#6c757d", linestyle="--", linewidth=1, alpha=0.5,
               label="Prophet baseline")
    for bar, val in zip(bars, rmses):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                f"${val:,}", ha="center", va="bottom", fontsize=10, fontweight="500")
    ax.set_ylabel("Test RMSE ($)", fontsize=11)
    ax.set_title("Model Comparison — Test RMSE", fontsize=12)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("""
    **Lessons learned:**
    - Monthly data (31 rows) caused severe overfitting → switching to weekly was critical
    - Adding `lag_52` caused data loss, hurt performance → removed
    - `month` and `quarter` were redundant per SHAP → `week` already encodes this
    - GridSearch reduced overfitting (Train R²: 0.90 → 0.75), test performance maintained
    """)

    

print(df['Sales'].describe())




