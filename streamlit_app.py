import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

# ────────────────────────────────────────────────────────
# Page configuration
# ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Real Estate Investment Advisor",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 Real Estate Investment Advisor")

# ────────────────────────────────────────────────────────
# Load model safely
# ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_file = Path(__file__).parent / "best_classifier_model.pkl"
    
    if not model_file.exists():
        st.error("❌ Model file not found. Make sure best_classifier_model.pkl is in the same folder.")
        return None

    try:
        with open(model_file, "rb") as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        st.error(f"❌ Unable to load model: {e}")
        return None

model = load_model()

if model is None:
    st.stop()

# ────────────────────────────────────────────────────────
# User inputs
# ────────────────────────────────────────────────────────
st.sidebar.header("📊 Property Inputs")

price = st.sidebar.number_input("Price (in Lakhs)", min_value=0.0, step=1.0)
size_sqft = st.sidebar.number_input("Size (Sq Ft)", min_value=0.0, step=10.0)
bhk = st.sidebar.selectbox("BHK", [1, 2, 3, 4, 5])
amenities = st.sidebar.slider("Amenities Score", 0, 10, 5)

# ────────────────────────────────────────────────────────
# Run prediction
# ────────────────────────────────────────────────────────
if st.sidebar.button("Predict"):
    input_df = pd.DataFrame([{
        "Price_in_Lakhs": price,
        "Size_in_SqFt": size_sqft,
        "BHK": bhk,
        "Amenities": amenities
    }])

    try:
        prediction = model.predict(input_df)[0]
    except Exception as e:
        st.error(f"❌ Prediction error: {e}")
        st.stop()

    if prediction == 1:
        st.success("✅ Good Investment")
    else:
        st.warning("⚠️ Not a Good Investment")
