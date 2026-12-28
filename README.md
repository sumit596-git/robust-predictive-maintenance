# Robust Predictive Maintenance
## Live Demo

[Open the Predictive Maintenance App](https://robust-predictive-maintenance-fbkpoozjbn2jnjua5mma5d.streamlit.app/)
## Project Overview

An end-to-end machine learning project designed to predict
machine failures using industrial sensor data.

The project focuses on model performance and robustness
under missing values and noisy sensor readings.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit

## Project Workflow

1. Exploratory Data Analysis
2. Data Preprocessing
3. Feature Engineering
4. Model Training and Hyperparameter Tuning
5. Robustness Testing
6. Streamlit Application

## Key Features

- Machine failure prediction
- Sensor data preprocessing
- KNN-based missing value imputation
- Feature engineering
- Adjustable sensor inputs
- Failure probability prediction

## Project Structure

```text
robust-predictive-maintenance/
├── notebooks/
├── app.py
├── prediction_bundle.pkl
└── README.md

## Model Performance

The final Gradient Boosting model was evaluated on the held-out test set.

| Metric | Score |
|--------|-------|
| Accuracy | 99.00% |
| Precision | 90.00% |
| Recall | 79.41% |
| F1-score | 84.38% |

### Confusion Matrix

| | Predicted Normal | Predicted Failure |
|---|---:|---:|
| Actual Normal | 1926 | 6 |
| Actual Failure | 14 | 54 |

### Classification Threshold

The final classification threshold is 0.3.

### Model Selection

Gradient Boosting was selected following model comparison
and hyperparameter tuning.

### Missing Value Handling

KNN imputation was selected after comparing mean, median,
and KNN imputation under different levels of missingness.

### Robustness Testing

The model was evaluated under missing sensor readings
and noisy input conditions.
