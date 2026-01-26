import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Real Estate Investment Advisor",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 Real Estate Investment Advisor")
st.write("Analyze property investment potential using a trained ML model.")

# -----------------------------
# Utility: Safe Model Loader
# -----------------------------
@st.cache_resource(show_spinner="Loading ML model...")
def load_model():
    try:
        model_path = "model.pkl"   # make sure this file exists in repo
        model = joblib.load(model_path)
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None


@st.cache_data(show_spinner="Loading dataset...")
def load_data():
    try:
        data = pd.read_csv("data.csv")  # optional dataset
        return data
    except:
        return None


# -----------------------------
# Load model
# -----------------------------
model = load_model()

if model is None:
    st.stop()

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("📊 Property Details")

area = st.sidebar.number_input("Area (sq ft)", min_value=200, max_value=10000, value=1200)
bedrooms = st.sidebar.number_input("Bedrooms", min_value=1, max_value=10, value=2)
bathrooms = st.sidebar.number_input("Bathrooms", min_value=1, max_value=10, value=2)
location_score = st.sidebar.slider("Location Score (1-10)", 1, 10, 7)
property_age = st.sidebar.number_input("Property Age (years)", min_value=0, max_value=100, value=5)

# -----------------------------
# Prediction
# -----------------------------
if st.sidebar.button("🔮 Predict Investment Value"):

    input_data = np.array([[area, bedrooms, bathrooms, location_score, property_age]])

    try:
        prediction = model.predict(input_data)[0]

        st.success("✅ Prediction Successful!")
        st.metric(label="Estimated Property Value", value=f"₹ {prediction:,.2f}")

    except Exception as e:
        st.error(f"❌ Prediction Error: {e}")

# -----------------------------
# Optional Data Preview
# -----------------------------
st.subheader("📁 Dataset Preview")

data = load_data()
if data is not None:
    st.dataframe(data.head())
else:
    st.info("Dataset not found. Upload `data.csv` to preview data.")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.caption("Built with ❤️ using Streamlit & Machine Learning")
