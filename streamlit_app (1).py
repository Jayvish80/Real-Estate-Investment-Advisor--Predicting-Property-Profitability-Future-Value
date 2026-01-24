import streamlit as st
import pandas as pd
import numpy as np
import pickle

# 💾 Load saved models
@st.cache_resource
def load_models():
    try:
        clf = pickle.load(open('best_classifier_model.pkl', 'rb'))
    except FileNotFoundError:
        st.error("Classifier model file not found!")
        clf = None
    return clf

model = load_models()

st.title("🏠 Real Estate Investment Advisor")

st.write("""
This app predicts whether a property is a *Good Investment* and helps interpret input data.
""")

# --- User inputs ---
st.sidebar.header("Enter Property Details:")

price = st.sidebar.number_input("Price (in Lakhs)", min_value=0.0)
size_sqft = st.sidebar.number_input("Size (sq ft)", min_value=0.0)
city = st.sidebar.selectbox("City", ["Delhi", "Mumbai", "Bangalore", "Chennai", "Other"])
bhk = st.sidebar.selectbox("BHK", [1, 2, 3, 4, 5])

# Add other inputs depending on available features
# Example:
amenities = st.sidebar.slider("Amenities Score", 0, 10, 5)

if st.sidebar.button("Predict"):
    if model is None:
        st.error("Model did not load properly.")
    else:
        # ➤ Prepare input
        user_data = pd.DataFrame([{
            'Price_in_Lakhs': price,
            'Size_in_SqFt': size_sqft,
            'City': city,
            'BHK': bhk,
            'Amenities': amenities
        }])

        try:
            prediction = model.predict(user_data)[0]
            proba = model.predict_proba(user_data)[0][1]
        except Exception as e:
            st.error(f"Prediction error: {e}")
        else:
            st.subheader("📊 Prediction Results")
            if prediction == 1:
                st.success(f"🟢 Good Investment! (Confidence: {proba:.2f})")
            else:
                st.warning(f"🔴 Not a Good Investment (Confidence: {1-proba:.2f})")