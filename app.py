import streamlit as st
import pandas as pd
import pickle
import joblib

# Load the saved polynomial transformer and model
with open('ice_cream_model.pkl', 'rb') as f:
    poly, model = pickle.load(f)

# App Title and Description
st.set_page_config(page_title="Ice Cream Sales Predictor", page_icon="🍦")
st.title("🍦 Ice Cream Sales Prediction App")
st.write("Predict daily ice cream sales using **Polynomial Regression** based on temperature and promotional advertisements.")

st.divider()

# User Inputs
col1, col2 = st.columns(2)

with col1:
    temperature = st.number_input(
        "Temperature (°C)", 
        min_value=10.0, 
        max_value=50.0, 
        value=28.0, 
        step=0.5
    )

with col2:
    advertisements = st.number_input(
        "Number of Advertisements", 
        min_value=0, 
        max_value=20, 
        value=3, 
        step=1
    )

# Predict Button
if st.button("Predict Daily Sales", type="primary"):
    # Prepare input data
    input_df = pd.DataFrame({
        'Temperature': [temperature],
        'Advertisements': [advertisements]
    })
    
    # Transform and Predict
    input_poly = poly.transform(input_df)
    predicted_sales = model.predict(input_poly)[0]
    
    # Convert hundreds of rupees to exact rupees
    exact_rupees = predicted_sales * 100
    
    st.success(f"### Predicted Sales: {predicted_sales:.2f} (hundreds of ₹)")
    st.info(f"💰 Total Estimated Revenue: **₹{exact_rupees:,.2f}**")
