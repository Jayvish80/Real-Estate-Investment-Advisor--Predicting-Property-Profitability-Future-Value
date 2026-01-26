import streamlit as st
import numpy as np
import joblib
import os
import pandas as pd

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Real Estate Investment Advisor",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 Real Estate Investment Advisor")
st.markdown("Make smarter property investment decisions using Machine Learning.")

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
st.subheader("📌 Enter Property Details")

area = st.number_input("Area (sq ft)", 200, 10000, 1200)
bedrooms = st.number_input("Bedrooms", 1, 10, 2)
bathrooms = st.number_input("Bathrooms", 1, 10, 2)
location_score = st.slider("Location Score (1–10)", 1, 10, 7)
property_age = st.number_input("Property Age (years)", 0, 100, 5)

# ---------------- Prediction ----------------
if st.button("🔮 Predict Property Value"):
    try:
        features = np.array([[area, bedrooms, bathrooms, location_score, property_age]])
        prediction = model.predict(features)[0]

        st.success("✅ Prediction Successful")
        st.metric("Estimated Property Value", f"₹ {prediction:,.2f}")

        # ---------------- Charts Section ----------------
        st.markdown("## 📊 Property Insights (Visual Analysis)")

        # Create DataFrame
        chart_data = pd.DataFrame({
            "Feature": ["Area", "Bedrooms", "Bathrooms", "Location Score", "Property Age"],
            "Value": [area, bedrooms, bathrooms, location_score, property_age]
        })

        # 1️⃣ Bar Chart
        st.subheader("📊 Feature Comparison (Bar Chart)")
        st.bar_chart(chart_data.set_index("Feature"))

        # 2️⃣ Line Chart
        st.subheader("📈 Feature Trend (Line Chart)")
        st.line_chart(chart_data.set_index("Feature"))

        # 3️⃣ Area Chart
        st.subheader("🌊 Feature Distribution (Area Chart)")
        st.area_chart(chart_data.set_index("Feature"))

        # 4️⃣ Table View
        st.subheader("📋 Raw Input Data")
        st.dataframe(chart_data, use_container_width=True)

    except Exception as e:
        st.error("❌ Prediction failed")
        st.code(str(e))

# ---------------- FOOTERS (DIFFERENT STYLES) ----------------
st.markdown("---")

# Footer style 1 – Simple
st.caption("Built with Streamlit & Machine Learning")

# Footer style 2 – Emoji rich
st.markdown("💡 **AI-Powered | Real Estate | Smart Decisions**")

# Footer style 3 – Centered HTML
st.markdown(
    """
    <div style="text-align:center; padding:10px; color:gray;">
        © 2026 Real Estate Investment Advisor • Made with ❤️ & Python
    </div>
    """,
    unsafe_allow_html=True
)

# Footer style 4 – Product style
st.markdown(
    """
    🚀 **Real Estate Investment Advisor**  
    Helping investors evaluate property value using data-driven insights.
    """
)
