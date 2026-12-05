# Sensor Fault Detection Under Noise

Live app: https://iot-sensor-fault-detection.streamlit.app/

This is my machine learning project for classifying whether a machine is Normal (0) or Faulty (1) from its sensor readings. I used the AI4I 2020 Predictive Maintenance dataset, which has 10,000 rows. I kept five sensor columns: air temperature, process temperature, rotational speed, torque and tool wear.

The main question was how much the models get worse when the sensor data is noisy. I added Gaussian noise (sigma = 0.1, 0.2 and 0.3) to the standardised features and trained and tested seven models at every noise level: Logistic Regression, Linear SVM, Polynomial SVM (degree 2 and 3), Decision Tree, Random Forest and an RBF SVM as a bonus. The train-test split is the same for every noise level, so noise is the only thing that changes.

Only about 3.4% of the machines are faulty, so accuracy alone is misleading (always predicting Normal already gives 96.6%). Because of this I used `class_weight='balanced'` and looked mostly at F1-score and ROC-AUC. Random Forest did best in my runs, and every model got worse as the noise went up.

## Streamlit app

The app loads the saved models and lets you set the five sensor values with sliders, pick a noise level and a model, and see the prediction with a fault probability. It also shows what all seven models say about the same reading, plus the benchmark chart and table. There is a dark mode toggle in the sidebar.

## Files

- `MLC_Project_AI4I.ipynb`: the notebook (EDA, tuning, noise experiments, plots)
- `app.py`: the Streamlit app
- `ai4i2020.csv`: the dataset
- `fault_detection_bundle.joblib`: saved scaler, models for each noise level, and results
- `fault_detection_results.csv`: all metrics for every model and noise level
- `viz*.png`: the plots made in the notebook
- `requirements.txt`: packages needed

## Running it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

On Windows, if `streamlit` is not recognised, use `python -m streamlit run app.py`.

To redo the training and plots, run the notebook from top to bottom with `ai4i2020.csv` in the same folder.
