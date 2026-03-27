import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load('health_risk.pkl')

st.title("Healthcare Risk Stratification App")

# User inputs
age = st.number_input("Age", min_value=0)
length_of_stay = st.number_input("Length of Stay (days)", min_value=0)
treatment_cost = st.number_input("Treatment Cost", min_value=0.0)


if st.button("Predict"):
    # Ensure column names exactly match model's training columns
    input_data = pd.DataFrame([[age, length_of_stay, treatment_cost ]],
                              columns=['Age', 'LengthofStay', 'TreatmentCost' ])
    
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    
    st.write(f"Risk prediction: {'High risk' if prediction == 1 else 'Low risk'}")
    st.write(f"Risk probability: {round(probability, 2)}")

    input_data = pd.DataFrame([[ age, length_of_stay, treatment_cost]],
                          columns=[ 'Age','LengthofStay', 'TreatmentCost'])