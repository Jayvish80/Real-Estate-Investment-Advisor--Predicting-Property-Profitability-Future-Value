import streamlit as st
import numpy as np
import joblib
import os

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Real Estate Investment Advisor",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 Real Estate Investment Advisor")

# ---------------- Debug Info ----------------
st.write("✅ App started successfully")

# ---------------- Model Loader ----------------
@st.cache_resource
def load_model():
    if not os.path.exists("model.pkl"):
        st.error("❌ model.pkl file not found in repository")
        st.stop()

    try:
        model = joblib.load("model.pkl")
        return model
    except Exception as e:
        st.error("❌ Model loading failed")
        st.code(str(e))
        st.stop()

model = load_model()

# ---------------- User Inputs ----------------
st.subheader("Enter Property Details")

area = st.number_input("Area (sq ft)", 200, 10000, 1200)
bedrooms = st.number_input("Bedrooms", 1, 10, 2)
bathrooms = st.number_input("Bathrooms", 1, 10, 2)
location_score = st.slider("Location Score", 1, 10, 7)
property_age = st.number_input("Property Age (years)", 0, 100, 5)

# ---------------- Prediction ----------------
if st.button("Predict Price"):
    try:
        features = np.array([[area, bedrooms, bathrooms, location_score, property_age]])
        prediction = model.predict(features)

        st.success("✅ Prediction Successful")
        st.metric("Estimated Property Value", f"₹ {prediction[0]:,.2f}")

    except Exception as e:
        st.error("❌ Prediction failed")
        st.code(str(e))

st.caption("Built with Streamlit & Machine Learning")
