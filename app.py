import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Industrial Fault Detection (AI4I 2020)",
    page_icon="⚙️",
    layout="wide"
)

@st.cache_resource
def load_bundle(path="fault_detection_bundle.joblib"):
    return joblib.load(path)

try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("`fault_detection_bundle.joblib` nahi mila. Pehle notebook ka Cell 4 run karke bundle save karo.")
    st.stop()

scaler = bundle["scaler"]
models = bundle["models"]
feature_cols = bundle["feature_cols"]
feature_stats = bundle["feature_stats"]
results_df = bundle["results_df"]

st.title("⚙️ Industrial Sensor Fault Detection Under Noise")
st.caption("Binary Fault Classification (**Normal `0`** vs. **Faulty `1`**) on AI4I 2020 Predictive Maintenance Data")

# --- Sidebar Controls ---
st.sidebar.header("Simulation & Model Settings")

noise_levels = sorted(list(models.keys()))
selected_sigma = st.sidebar.selectbox(
    "Gaussian Noise Level (σ)",
    options=noise_levels,
    index=0,
    help="Select test/inference noise level σ (0.0 = clean)"
)

model_names = list(models[selected_sigma].keys())
default_idx = model_names.index("Random Forest") if "Random Forest" in model_names else 0
selected_model_name = st.sidebar.selectbox(
    "Classification Model",
    options=model_names,
    index=default_idx
)

add_live_noise = st.sidebar.checkbox(
    "Apply live Gaussian noise to current sensor input",
    value=(selected_sigma > 0.0)
)

# --- 5 Sensor Input Sliders ---
st.subheader("1. Enter Machinery Sensor Readings")
cols = st.columns(3)
raw_inputs = {}

for idx, col_name in enumerate(feature_cols):
    stats = feature_stats[col_name]
    min_val = float(stats["min"])
    max_val = float(stats["max"])
    mean_val = float(stats["mean"])
    step_val = round((max_val - min_val) / 200.0, 4) if max_val > min_val else 0.01

    with cols[idx % 3]:
        raw_inputs[col_name] = st.slider(
            label=col_name,
            min_value=min_val,
            max_value=max_val,
            value=mean_val,
            step=step_val
        )

input_df = pd.DataFrame([raw_inputs], columns=feature_cols)
scaled_input = scaler.transform(input_df)

if add_live_noise and selected_sigma > 0.0:
    rng = np.random.default_rng(42)
    final_input = scaled_input + rng.normal(0.0, selected_sigma, size=scaled_input.shape)
else:
    final_input = scaled_input

# --- Prediction ---
st.subheader("2. Fault Prediction")
model = models[selected_sigma][selected_model_name]
pred = int(model.predict(final_input)[0])

confidence_text = ""
if hasattr(model, "predict_proba"):
    probs = model.predict_proba(final_input)[0]
    confidence_text = f"Fault Probability: **{probs[1] * 100:.2f}%** | Normal Probability: **{probs[0] * 100:.2f}%**"
elif hasattr(model, "decision_function"):
    score = float(model.decision_function(final_input)[0])
    confidence_text = f"Decision Function Score: **{score:.4f}**"

if pred == 1:
    st.error(f"**Prediction: FAULTY (`1`)** — Potential machine failure detected using **{selected_model_name}** at **σ = {selected_sigma}**.")
else:
    st.success(f"**Prediction: NORMAL (`0`)** — Machine operating normally using **{selected_model_name}** at **σ = {selected_sigma}**.")

if confidence_text:
    st.markdown(confidence_text)

# --- Model Benchmark Table ---
st.subheader("3. Benchmark Metrics Across Noise Levels")
filtered_df = results_df[results_df["Model"] == selected_model_name].reset_index(drop=True)

tab1, tab2 = st.tabs([f"{selected_model_name} (All Noise Levels)", "All Models (Selected σ)"])

with tab1:
    st.dataframe(filtered_df, width="stretch")

with tab2:
    sigma_df = results_df[results_df["Noise (sigma)"] == selected_sigma].reset_index(drop=True)
    st.dataframe(sigma_df, width="stretch")