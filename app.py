import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Industrial IoT Fault Detection",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Modern Dashboard Look ---
st.markdown("""
<style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #161b22 0%, #1f2937 100%);
        border: 1px solid #30363d;
        border-left: 5px solid #38bdf8;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0 0 0.35rem 0;
    }
    .hero-sub {
        font-size: 0.96rem;
        color: #94a3b8;
        margin: 0;
    }
    .status-fault {
        background: rgba(239, 68, 68, 0.14);
        border: 1px solid rgba(239, 68, 68, 0.55);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    .status-normal {
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.55);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    .status-heading-fault {
        color: #f87171;
        font-size: 1.25rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .status-heading-normal {
        color: #34d399;
        font-size: 1.25rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .status-desc {
        color: #cbd5e1;
        font-size: 0.9rem;
        margin: 0;
    }
    div[data-testid="stMetric"] {
        background-color: #161b22;
        border: 1px solid #262c36;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_bundle():
    return joblib.load("fault_detection_bundle.joblib")


try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("`fault_detection_bundle.joblib` nahi mili! Pehle Jupyter Notebook se model bundle export karo.")
    st.stop()

scaler = bundle["scaler"]
feature_cols = bundle["feature_cols"]
all_models = bundle["all_models"]
results_df = bundle["results_df"]
model_names = list(bundle["clean_models"].keys())

# --- Initialize Preset Session State ---
defaults = {
    "vib_val": 0.54,
    "temp_val": 90.5,
    "press_val": 8.50,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def apply_preset(vib, temp, press):
    st.session_state.vib_val = vib
    st.session_state.temp_val = temp
    st.session_state.press_val = press


# --- Hero Header ---
st.markdown("""
<div class="hero-banner">
    <p class="hero-title">⚙️ Industrial IoT Sensor Fault Detection & Noise Robustness Studio</p>
    <p class="hero-sub">
        Binary machinery state classification (<b>Normal 0</b> vs. <b>Faulty 1</b>) with leakage-free scaling,
        5-fold stratified hyperparameter tuning, and Gaussian noise stress testing (<b>σ = 0.0, 0.1, 0.2, 0.3</b>).
    </p>
</div>
""", unsafe_allow_html=True)

# Top Summary Strip
k1, k2, k3, k4 = st.columns(4)
k1.metric("Dataset Records", "1,000 Rows")
k2.metric("Active Signals", "3 Sensors")
k3.metric("Tuned Classifiers", f"{len(model_names)} Models")
k4.metric("Noise Testbeds", "σ ∈ {0.0–0.3}")

# --- Sidebar Controls ---
st.sidebar.header("🎛️ Sensor & Noise Controls")

st.sidebar.caption("Quick Test Presets")
p1, p2 = st.sidebar.columns(2)
p1.button("Nominal", use_container_width=True, on_click=apply_preset, args=(0.54, 90.5, 8.50))
p2.button("High Vib", use_container_width=True, on_click=apply_preset, args=(0.95, 92.0, 8.60))

p3, p4 = st.sidebar.columns(2)
p3.button("High Temp", use_container_width=True, on_click=apply_preset, args=(0.60, 126.5, 8.50))
p4.button("High Press", use_container_width=True, on_click=apply_preset, args=(0.55, 88.0, 9.85))

st.sidebar.markdown("---")
vibration = st.sidebar.slider("Vibration (mm/s)", min_value=0.10, max_value=1.00, step=0.01, key="vib_val")
temperature = st.sidebar.slider("Temperature (°C)", min_value=50.0, max_value=130.0, step=0.5, key="temp_val")
pressure = st.sidebar.slider("Pressure (bar)", min_value=7.00, max_value=10.00, step=0.05, key="press_val")

st.sidebar.markdown("---")
sigma = st.sidebar.select_slider(
    "Inject Gaussian Noise (σ)",
    options=[0.0, 0.1, 0.2, 0.3],
    value=0.0,
    help="Standardized features mein N(0, σ²) Gaussian noise add karta hai."
)
selected_model_name = st.sidebar.selectbox("Select Classification Model", model_names, index=1)
noise_seed = st.sidebar.number_input("Noise Random Seed", min_value=0, max_value=9999, value=42, step=1)

# --- Tabs ---
tab1, tab2, tab3 = st.tabs([
    "🔍 Live Fault Simulator",
    "📈 Noise Robustness Charts",
    "📊 Full Benchmark Table"
])

# === TAB 1: LIVE SIMULATOR ===
with tab1:
    raw_input = pd.DataFrame([[vibration, temperature, pressure]], columns=feature_cols)
    scaled_input = scaler.transform(raw_input)

    if sigma > 0.0:
        rng = np.random.default_rng(int(noise_seed))
        noise_vec = rng.normal(0, sigma, size=scaled_input.shape)
        final_input = scaled_input + noise_vec
    else:
        noise_vec = np.zeros_like(scaled_input)
        final_input = scaled_input

    model = all_models[sigma][selected_model_name]
    pred = int(model.predict(final_input)[0])

    if hasattr(model, "predict_proba"):
        fault_prob = float(model.predict_proba(final_input)[0][1])
    else:
        decision_val = float(model.decision_function(final_input)[0])
        fault_prob = float(1.0 / (1.0 + np.exp(-decision_val)))

    risk_pct = round(fault_prob * 100, 1)

    col_left, col_right = st.columns([1.15, 1], gap="large")

    with col_left:
        if pred == 1:
            st.markdown(f"""
            <div class="status-fault">
                <p class="status-heading-fault">🚨 FAULTY CONDITION DETECTED (Class 1)</p>
                <p class="status-desc">
                    <b>{selected_model_name}</b> flagged an abnormal operating state at noise level <b>σ = {sigma:.1f}</b>.
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="status-normal">
                <p class="status-heading-normal">✅ NORMAL OPERATING CONDITION (Class 0)</p>
                <p class="status-desc">
                    <b>{selected_model_name}</b> indicates nominal machine behavior at noise level <b>σ = {sigma:.1f}</b>.
                </p>
            </div>
            """, unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Classifier", selected_model_name)
        m2.metric("Noise (σ)", f"{sigma:.1f}")
        m3.metric("Estimated Fault Risk Score", f"{risk_pct:.1f}%")

        # Gauge Chart for Estimated Fault Risk Score
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_pct,
            number={"suffix": "%", "font": {"size": 26}},
            title={"text": "Estimated Fault Risk Index", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#ef4444" if pred == 1 else "#10b981"},
                "steps": [
                    {"range": [0, 40], "color": "rgba(16, 185, 129, 0.14)"},
                    {"range": [40, 70], "color": "rgba(245, 158, 11, 0.14)"},
                    {"range": [70, 100], "color": "rgba(239, 68, 68, 0.14)"},
                ],
                "threshold": {
                    "line": {"color": "#f8fafc", "width": 2},
                    "thickness": 0.75,
                    "value": 50
                }
            }
        ))
        fig_gauge.update_layout(
            height=220,
            margin=dict(l=20, r=20, t=35, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "#e2e8f0"}
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_right:
        st.markdown(f"#### Tuned Metrics at σ = {sigma:.1f}")
        row = results_df[
            (results_df["Noise (sigma)"] == sigma) &
            (results_df["Model"] == selected_model_name)
        ].iloc[0]

        b1, b2, b3 = st.columns(3)
        b1.metric("Test Acc", f"{row['Test Acc'] * 100:.2f}%")
        b2.metric("F1-Score", f"{row['F1-Score']:.4f}")
        b3.metric("ROC-AUC", f"{row['ROC-AUC']:.4f}")

        b4, b5, b6 = st.columns(3)
        b4.metric("Train Acc", f"{row['Train Acc'] * 100:.2f}%")
        b5.metric("Precision", f"{row['Precision']:.4f}")
        b6.metric("Recall", f"{row['Recall']:.4f}")

        st.markdown("#### Feature Transformation Pipeline")
        transform_df = pd.DataFrame({
            "Sensor": ["Vibration", "Temperature", "Pressure"],
            "Raw": raw_input.iloc[0].values,
            "Scaled (z)": np.round(scaled_input[0], 3),
            "Noise": np.round(noise_vec[0], 3),
            "Final": np.round(final_input[0], 3)
        })
        st.dataframe(transform_df, use_container_width=True, hide_index=True)

    # All-Models Consensus Table for Current Input
    st.markdown("---")
    st.markdown(f"#### Multi-Model Consensus on Current Input (σ = {sigma:.1f})")
    consensus_rows = []
    for m_name in model_names:
        m_obj = all_models[sigma][m_name]
        m_pred = int(m_obj.predict(final_input)[0])
        if hasattr(m_obj, "predict_proba"):
            m_prob = float(m_obj.predict_proba(final_input)[0][1])
        else:
            d_val = float(m_obj.decision_function(final_input)[0])
            m_prob = float(1.0 / (1.0 + np.exp(-d_val)))
        m_row = results_df[
            (results_df["Noise (sigma)"] == sigma) &
            (results_df["Model"] == m_name)
        ].iloc[0]
        consensus_rows.append({
            "Model": m_name,
            "Prediction": "🚨 Faulty (1)" if m_pred == 1 else "✅ Normal (0)",
            "Estimated Fault Risk (%)": round(m_prob * 100, 1),
            "Test Acc": m_row["Test Acc"],
            "F1-Score": m_row["F1-Score"],
            "ROC-AUC": m_row["ROC-AUC"]
        })
    st.dataframe(pd.DataFrame(consensus_rows), use_container_width=True, hide_index=True)

# === TAB 2: INTERACTIVE CHARTS ===
with tab2:
    st.subheader("Impact of Increasing Gaussian Noise Across Classifiers")
    c1, c2 = st.columns(2)

    with c1:
        fig_acc = px.line(
            results_df, x="Noise (sigma)", y="Test Acc", color="Model",
            markers=True, title="Test Accuracy vs. Noise Level (σ)"
        )
        fig_acc.update_xaxes(tickvals=[0.0, 0.1, 0.2, 0.3])
        st.plotly_chart(fig_acc, use_container_width=True)

    with c2:
        fig_auc = px.line(
            results_df, x="Noise (sigma)", y="ROC-AUC", color="Model",
            markers=True, title="ROC-AUC Score vs. Noise Level (σ)"
        )
        fig_auc.update_xaxes(tickvals=[0.0, 0.1, 0.2, 0.3])
        st.plotly_chart(fig_auc, use_container_width=True)

    st.subheader("Linear vs. Polynomial SVM Comparison")
    svm_df = results_df[results_df["Model"].isin(["SVM (Linear)", "SVM (Poly deg=2)", "SVM (Poly deg=3)"])]
    metric_choice = st.radio(
        "Select Metric for SVM Kernel Comparison:",
        ["Test Acc", "F1-Score", "Recall", "ROC-AUC"],
        horizontal=True
    )
    fig_svm = px.bar(
        svm_df, x="Noise (sigma)", y=metric_choice, color="Model",
        barmode="group", title=f"SVM Kernel Comparison: {metric_choice}"
    )
    fig_svm.update_xaxes(type="category")
    st.plotly_chart(fig_svm, use_container_width=True)

# === TAB 3: BENCHMARK TABLE ===
with tab3:
    st.subheader("Complete Tuned Evaluation Results (All Noise Levels)")
    noise_filter = st.multiselect(
        "Filter by Noise Level (σ):",
        options=[0.0, 0.1, 0.2, 0.3],
        default=[0.0, 0.1, 0.2, 0.3]
    )
    filtered_df = results_df[results_df["Noise (sigma)"].isin(noise_filter)]
    st.dataframe(filtered_df, use_container_width=True, hide_index=True)

    csv_data = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Filtered Results (CSV)",
        data=csv_data,
        file_name="fault_detection_results.csv",
        mime="text/csv"
    )
