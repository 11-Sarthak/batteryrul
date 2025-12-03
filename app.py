import streamlit as st
import pandas as pd
import joblib

# Load trained model
model_file = "xgb_battery_url.joblib"
model = joblib.load(model_file)

st.title("🔋 EV Battery RUL (Remaining Useful Life) Prediction App")

st.markdown("""
This app uses an **XGBoost (XGB) Regression Model** to predict the Remaining Useful Life (RUL) of EV batteries.  
Provide battery parameters in the form below to get a prediction.  
""")

# Sidebar / Input form
with st.form("battery_form"):
    cycle_index = st.number_input("Cycle Index", min_value=0, value=1)
    discharge_time = st.number_input("Discharge Time (s)", min_value=0, value=2500)
    decrement = st.number_input("Decrement 3.6-3.4V (s)", min_value=0, value=1100)
    max_voltage = st.number_input("Max Voltage Discharge (V)", min_value=0.0, value=3.6, format="%.2f")
    min_voltage = st.number_input("Min Voltage Charge (V)", min_value=0.0, value=3.2, format="%.2f")
    time_415 = st.number_input("Time at 4.15V (s)", min_value=0, value=5400)
    time_constant = st.number_input("Time Constant Current (s)", min_value=0, value=6700)
    charging_time = st.number_input("Charging Time (s)", min_value=0, value=10700)

    submitted = st.form_submit_button("🔮 Predict RUL")

if submitted:
    # Create DataFrame for prediction
    input_data = pd.DataFrame([{
        "Cycle_Index": cycle_index,
        "Discharge Time (s)": discharge_time,
        "Decrement 3.6-3.4V (s)": decrement,
        "Max. Voltage Dischar. (V)": max_voltage,
        "Min. Voltage Charg. (V)": min_voltage,
        "Time at 4.15V (s)": time_415,
        "Time constant current (s)": time_constant,
        "Charging time (s)": charging_time
    }])

    prediction = model.predict(input_data)
    rul = prediction[0]

    # Interpret RUL
    if rul > 800:
        status = "🔋 High RUL, battery is almost new"
    elif rul > 300:
        status = "⚡ Mid-life battery"
    else:
        status = "⚠️ Low RUL, battery nearing end of life"

    st.success(f"✅ Predicted Remaining Useful Life (RUL): **{rul:.2f} cycles** → {status}")

# Model Performance Section
st.subheader("📊 Model Performance (on Test Data)")
st.markdown("""
Here are the evaluation results of the trained **XGBoost Regressor** model:
- **Mean Absolute Error (MAE):** 2.74 cycles  
- **Root Mean Squared Error (RMSE):** 4.13 cycles  
""")
