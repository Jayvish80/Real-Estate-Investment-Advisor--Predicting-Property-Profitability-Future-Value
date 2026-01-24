import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(
    page_title="Real Estate Investment Advisor",
    page_icon="🏠",
    layout="centered"
)

# --------------------------------------------------
# Model loader (Streamlit Cloud safe)
# --------------------------------------------------
@st.cache_resource(show_spinner="Loading ML model...")
def load_model():
    model_path = Path(__file__).parent / "best_classifier_model.pkl"

    if not model_path.exists():
        st.error("❌ Model file not found. Ensure `best_classifier_model.pkl` is in the root directory.")
        return None

    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        st.error(f"❌ Model loading failed: {e}")
        return None


model = load_model()

if model is None:
    st.stop()

# --------------------------------------------------
# App UI
# --------------------------------------------------
st.title("🏠 Real Estate Investment Advisor")
st.markdown(
    "This app predicts whether a property is a **Good Investment** using a trained ML model."
)

st.sidebar.header("📊 Property Inputs")

price = st.sidebar.number_input("Price (in Lakhs)", min_value=1.0, step=1.0)
size = st.sidebar.number_input("Size (Sq Ft)", min_value=100.0, step=50.0)
bhk = st.sidebar.selectbox("BHK", [1, 2, 3, 4, 5])
amenities = st.sidebar.slider("Amenities Score", 0, 10, 5)

# --------------------------------------------------
# Prediction
# --------------------------------------------------
if st.sidebar.button("🔍 Predict Investment"):
    input_data = pd.DataFrame([{
        "Price_in_Lakhs": price,
        "Size_in_SqFt": size,
        "BHK": bhk,
        "Amenities": amenities
    }])

    try:
        prediction = model.predict(input_data)[0]

        if hasattr(model, "predict_proba"):
            confidence = model.predict_proba(input_data)[0][1]
        else:
            confidence = None

    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")
        st.stop()

    st.subheader("📈 Prediction Result")

    if prediction == 1:
        st.success("✅ **Good Investment**")
    else:
        st.warning("⚠️ **Not a Good Investment**")

    if confidence is not None:
        st.caption(f"Confidence Score: **{confidence:.2f}**")
