import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc

st.set_page_config(page_title="Churn", page_icon="👥", layout="wide")

st.title("👥 Project 2 — Customer Segmentation + Churn")

@st.cache_resource
def load_model():
    return joblib.load("../data/churn_model.pkl")

@st.cache_data
def load_test():
    X_train = joblib.load("../data/X_train_churn.pkl")
    X_test  = joblib.load("../data/X_test_churn.pkl")
    y_test  = joblib.load("../data/y_test_churn.pkl")
    return X_train, X_test, y_test

model = load_model()
X_train, X_test, y_test = load_test()

FEATURE_COLS = X_train.columns.tolist()
print(FEATURE_COLS)


c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("ROC-AUC", "0.84", "Test set")

with c2:
    st.metric("PR-AUC", "0.80", "Test set")

with c3:
    st.metric("Recall (Churn)", "0.82", "threshold=0.40")

with c4:
    st.metric("Customers", "793", "RFM segmented")

st.markdown("---")


tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Live Prediction",
    "📊 Confusion Matrix",
    "🧠 SHAP Analysis",
    "🏆 Segments"
])

with tab1:
    col_in, col_out = st.columns([1.2, 1])

    with col_in:
        st.markdown('**Customer profile')

        segment = st.selectbox(
            'Customer segment',
            ['At Risk', 'Lost', 'Loyal', 'Champions']
        )

        frequency = st.slider('Number of orders (Frequency)', 1, 20, 6, 1)
        monetary = st.slider('Total spend (Monetary)', 0, 25000, 3000, 250, format='$%4d')

    with col_out:
        segment_map = {'At Risk': 0, 'Lost': 1, 'Loyal': 2, 'Champions': 3}
        cluster_num = segment_map[segment]

        cluster_features = [0, 0, 0, 0]
        cluster_features[cluster_num] = 1

        X_input = pd.DataFrame([[frequency, monetary] + cluster_features], columns=FEATURE_COLS)

        churn_prob = model.predict_proba(X_input)[0][1]

        churn_prob = model.predict_proba(X_input)[0][1]

        risk_color = "#dc3545" if churn_prob >= 0.40 else "#2d9e6b"
        risk_label = "🔴 High risk" if churn_prob >= 0.40 else "🟢 Low risk"

        st.markdown(f"""
        <div style="background:#f8f9fa; border:1px solid #e9ecef;
                    border-radius:12px; padding:24px; text-align:center; margin-top:12px;">
            <div style="font-size:13px;color:#6c757d;margin-bottom:8px">
                Churn probability
            </div>
            <div style="font-size:42px;font-weight:700;color:{risk_color}">
                {churn_prob:.1%}
            </div>
            <div style="font-size:13px;margin-top:10px;color:{risk_color}">
                {risk_label}
            </div>
            <div style="font-size:11px;color:#6c757d;margin-top:8px">
                Decision threshold: 40%
            </div>
        </div>
        """, unsafe_allow_html=True)

with tab2:
    st.markdown("**2018 test set — confusion matrix & ROC curve**")

    from sklearn.metrics import confusion_matrix, roc_curve, auc

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.40).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    col1, col2 = st.columns(2)

    with col1:
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        im = ax1.imshow(cm, cmap='Blues')
        ax1.set_xticks([0, 1])
        ax1.set_yticks([0, 1])
        ax1.set_xticklabels(['Active', 'Churned'])
        ax1.set_yticklabels(['Active', 'Churned'])
        ax1.set_xlabel('Predicted')
        ax1.set_ylabel('Actual')
        ax1.set_title('Confusion Matrix (threshold=0.40)')
        for i in range(2):
            for j in range(2):
                ax1.text(j, i, cm[i, j], ha='center', va='center',
                        color='white' if cm[i,j] > cm.max()/2 else 'black',
                        fontsize=16)
        fig1.tight_layout()
        st.pyplot(fig1)
        plt.close()

    with col2:
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        ax2.plot(fpr, tpr, color='#1a73e8', linewidth=2, label=f'ROC (AUC={roc_auc:.3f})')
        ax2.plot([0, 1], [0, 1], color='#6c757d', linestyle='--', linewidth=1)
        ax2.set_xlabel('False Positive Rate')
        ax2.set_ylabel('True Positive Rate')
        ax2.set_title('ROC Curve')
        ax2.legend()
        ax2.spines[['top', 'right']].set_visible(False)
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close()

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
        shap.summary_plot(shap_vals, X_train, feature_names=FEATURE_COLS, plot_type='dot', show=False)

        fig2 = plt.gcf()
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close()
    st.markdown("<br>", unsafe_allow_html=True)
    st.info("""
    **Finding:** `cluster_2` (Loyal segment) was the most influential feature —
    Loyal customers are harder to predict than Champions, driving most model
    decisions. `Monetary` and `Frequency` follow — low spend/frequency increases
    churn risk. `cluster_0` and `cluster_1` (At Risk, Lost) had minimal additional
    impact since Recency-derived behavior already explains them.
    """)

    with tab4:
        st.markdown('**RFM segments - distribution & profiles**')

        rfm = pd.read_csv('../data/rfm_segments.csv')

        col1, col2 = st.columns(2)

        with col1:
            fig, ax = plt.subplots(figsize=(6, 4))
            segment_counts = rfm['Segment'].value_counts()
            colors_map = {'Champions': '#1D9E75', 'Loyal': '#378ADD',
                      'At Risk': '#D85A30', 'Lost': '#888780'}
            colors = [colors_map[s] for s in segment_counts.index]
            ax.bar(segment_counts.index, segment_counts.values, color=colors)
            ax.set_title('Customer Segment Distribution')
            ax.set_ylabel('Customers')
            ax.spines[['top', 'right']].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close()

        with col2:
            st.markdown('**Segment profiles (RFM averages)**')
            profile = rfm.groupby('Segment')[['Recency', 'Frequency', 'Monetary']].mean().round(1)
            profile = profile.reindex(['Champions', 'Loyal', 'At Risk', 'Lost'])
            st.dataframe(profile, use_container_width=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"""
            - **Champions** ({segment_counts['Champions']}): Recent, frequent, high spend
            - **Loyal** ({segment_counts['Loyal']}): Regular buyers, moderate spend  
            - **At Risk** ({segment_counts['At Risk']}): Inactive recently, action needed
            - **Lost** ({segment_counts['Lost']}): Long inactive, low value
            """)