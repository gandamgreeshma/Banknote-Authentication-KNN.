
import streamlit as st
import pickle
import numpy as np

# Load saved model and scaler
with open('banknote_knn_model.pkl', 'rb') as file:
    model_data = pickle.load(file)

model = model_data['model']
scaler = model_data['scaler']

# Page configuration
st.set_page_config(
    page_title="Banknote Authentication",
    page_icon="💵",
    layout="centered"
)

# Application title
st.title("💵 Banknote Authentication App")

st.write(
    "Enter the banknote measurements below "
    "to identify whether it is genuine or forged."
)

st.divider()

# User inputs
variance = st.number_input("Variance", value=0.0)
skewness = st.number_input("Skewness", value=0.0)
curtosis = st.number_input("Curtosis", value=0.0)
entropy = st.number_input("Entropy", value=0.0)

# Prediction button
if st.button("Predict Banknote", type="primary"):

    input_data = np.array([[
        variance,
        skewness,
        curtosis,
        entropy
    ]])

    # Apply the same scaler used during training
    scaled_data = scaler.transform(input_data)

    # Predict
    prediction = model.predict(scaled_data)[0]

    st.subheader("Prediction Result")

    if prediction == 0:
        st.success("Genuine Banknote")
    else:
        st.error("Forged Banknote")
