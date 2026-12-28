
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Page configuration
st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="⚙️",
    layout="centered"
)

# Load saved model bundle
@st.cache_resource
def load_bundle():
    return joblib.load("prediction_bundle.pkl")

bundle = load_bundle()

# Extract saved components
model = bundle["model"]
sensor_scaler = bundle["sensor_scaler"]
knn_imputer = bundle["knn_imputer"]
sensor_cols = bundle["sensor_cols"]
threshold = bundle["threshold"]

# Application title
st.title("⚙️ Robust Predictive Maintenance")

st.write(
    "Enter machine sensor readings to predict "
    "the probability of machine failure."
)

# Sensor inputs
st.subheader("Machine Sensor Readings")

air_temperature = st.number_input(
    "Air Temperature (K)", value=300.1
)

process_temperature = st.number_input(
    "Process Temperature (K)", value=310.1
)

rotational_speed = st.number_input(
    "Rotational Speed (rpm)", value=1500.0
)

torque = st.number_input(
    "Torque (Nm)", value=40.0
)

tool_wear = st.number_input(
    "Tool Wear (minutes)", value=100.0
)

machine_type = st.selectbox(
    "Machine Type", ["L", "M", "H"]
)

# Missing sensor simulation
st.subheader("Missing Sensor Simulation")

missing_cols = st.multiselect(
    "Select sensors with missing readings",
    options=sensor_cols
)

# Create input dataframe
input_data = pd.DataFrame({
    "Air temperature": [air_temperature],
    "Process temperature": [process_temperature],
    "Rotational speed": [rotational_speed],
    "Torque": [torque],
    "Tool wear": [tool_wear],
    "Type": [machine_type]
})

# Prediction button
if st.button("Predict Machine Failure"):

    # Simulate missing values
    for col in missing_cols:
        input_data.loc[0, col] = np.nan

    processed_data = input_data.copy()

    # Scale sensor readings
    scaled_sensors = sensor_scaler.transform(
        processed_data[sensor_cols]
    )

    # KNN imputation
    imputed_sensors = knn_imputer.transform(
        scaled_sensors
    )

    # Restore original sensor units
    restored_sensors = sensor_scaler.inverse_transform(
        imputed_sensors
    )

    processed_data[sensor_cols] = restored_sensors

    # Feature engineering
    processed_data["Temperature_difference"] = (
        processed_data["Process temperature"]
        - processed_data["Air temperature"]
    )

    processed_data["Mechanical_power"] = (
        2 * np.pi
        * processed_data["Rotational speed"]
        * processed_data["Torque"] / 60
    )

    # Model prediction
    failure_probability = model.predict_proba(
        processed_data
    )[0, 1]

    # Apply optimized threshold
    prediction = int(
        failure_probability >= threshold
    )

    # Display results
    st.subheader("Prediction Results")

    st.metric(
        "Machine Failure Probability",
        f"{failure_probability:.2%}"
    )

    if prediction == 1:
        st.error("⚠️ Machine Failure Predicted")
    else:
        st.success("✅ Machine Operating Normally")

    st.write(f"Decision Threshold: {threshold:.0%}")

    if missing_cols:
        st.info(
            "Missing readings were handled "
            "using KNN imputation."
        )

    with st.expander("View Processed Input Data"):
        st.dataframe(processed_data)
