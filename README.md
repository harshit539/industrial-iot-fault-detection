# Industrial IoT Sensor Fault Detection

Live app: https://iot-sensor-fault-detection.streamlit.app/

This project classifies machinery operating states (**Normal `0`** vs. **Faulty `1`**) using industrial sensor readings (**Vibration**, **Temperature**, and **Pressure**). It also tests how different scikit-learn models behave when Gaussian noise ($\sigma = 0.0, 0.1, 0.2, 0.3$) is added to scaled features, and includes a Streamlit app to test inputs and view results interactively.

## What This Project Covers
- Preprocessing with `StandardScaler` and hyperparameter tuning across multiple classifiers (SVM variants, Decision Tree, Random Forest, Logistic Regression).
- Noise robustness checks across $\sigma \in \{0.0, 0.1, 0.2, 0.3\}$ to see how model accuracy and metrics change under noisy sensor readings.
- An interactive Streamlit dashboard (`app.py`) with:
  - Live sensor sliders, preset test cases, and noise injection controls
  - Fault prediction status, risk gauge, feature scaling/noise step breakdown, and multi-model comparison on the current input
  - Interactive plots and benchmark metrics across noise levels

## Files in This Repository
- `app.py` — Streamlit frontend and prediction app
- `requirements.txt` — Required Python packages
- `fault_detection_bundle.joblib` — Exported scaler, trained models for each noise level, feature list, and evaluation table
- `fault_detection_results.csv` — Model evaluation metrics across noise levels
- `MLC Project.ipynb` — Notebook with data exploration, training, tuning, and noise experiments
- `industrial_fault_detection_data_1000.csv` — Dataset used for the project

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
