import streamlit as st
import pandas as pd
import pickle
import os

st.set_page_config(page_title="Real Estate Investment Advisor", layout="centered")

# ---------------------------------------------------
# Load model safely (Streamlit Cloud compatible)
# ---------------------------------------------------
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "best_classifier_model.pkl")

    if not os.path.exists(model_path):
        st.error("❌ Model file not found. Please check deployment files.")
        return None

    with open(model_path, "rb") as file:
        model = pickle.load(file)

    return model


model = load_model()

# ---------------------------------------------------
# UI
# ---------------------------------------------------
st.title("🏠 Real Estate Investment Advisor")
st.write("Predict whether a property is a **Good Investment** based on inputs.")

st.sidebar.header("📊 Property Details")

price = st.sidebar.number_input("Price (in Lakhs)", min_value=1.0)
size = st.sidebar.number_input("Size (Sq Ft)", min_value=100.0)
bhk = st.sidebar.selectbox("BHK", [1, 2, 3, 4, 5])
amenities = st.sidebar.slider("Amenities Score", 0, 10, 5)

if st.sidebar.button("🔍 Predict"):
    if model is None:
        st.stop()

    input_df = pd.DataFrame([{
        "Price_in_Lakhs": price,
        "Size_in_SqFt": size,
        "BHK": bhk,
        "Amenities": amenities
    }])

    try:
        prediction = model.predict(input_df)[0]
        confidence = model.predict_proba(input_df)[0][1]
    except Exception as e:
        st.error(f"Prediction failed: {e}")
    else:
        st.subheader("📈 Result")
        if prediction == 1:
            st.success(f"✅ Good Investment (Confidence: {confidence:.2f})")
        else:
            st.warning(f"⚠️ Not a Good Investment (Confidence: {1-confidence:.2f})")
