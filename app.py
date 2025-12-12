import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# -----------------------------------------------------------
# LOAD MODELS
# -----------------------------------------------------------
@st.cache_resource
def load_models():
    clf = joblib.load("models/good_investment_xgb.joblib")
    reg = joblib.load("models/future_price_xgb.joblib")
    return clf, reg

clf_model, reg_model = load_models()


# -----------------------------------------------------------
# HELPER — Find expected columns from pipeline
# -----------------------------------------------------------
def get_expected_columns(pipeline):
    try:
        pre = pipeline.named_steps["preprocessor"]
        cols = set()

        for name, trans, cols_in in pre.transformers_:
            if isinstance(cols_in, list):
                cols.update(cols_in)
        return cols
    except:
        return set()


# -----------------------------------------------------------
# HELPER — Prepare Input DataFrame (Fix missing columns)
# -----------------------------------------------------------
def prepare_input(input_df, pipeline):
    expected = get_expected_columns(pipeline)

    defaults = {
        "Amenities_Count": 0,
        "Owner_Type": "Owner",
        "Furnished_Status": "Unfurnished",
        "Facing": "East",
        "Availability_Status": "Ready_to_Move"
    }

    # Add missing expected columns
    for col in expected:
        if col not in input_df.columns:
            if col in defaults:
                input_df[col] = defaults[col]
            else:
                # numeric guess
                if any(k in col.lower() for k in ["count", "size", "nearby", "age", "price", "bhk", "floor"]):
                    input_df[col] = 0
                else:
                    input_df[col] = "Unknown"

    return input_df


# -----------------------------------------------------------
# STREAMLIT UI
# -----------------------------------------------------------
st.set_page_config(page_title="Real Estate Investment Assistant", layout="wide")
st.title("🏠 Real Estate Investment Assistant")
st.markdown("Predict **Good Investment** + **5-Year Price Forecast**")

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    state = st.text_input("State", "Karnataka")
    city = st.text_input("City", "Bengaluru")
    locality = st.text_input("Locality", "Whitefield")
    prop_type = st.selectbox("Property Type", ["Apartment", "Villa", "Independent House"])
    bhk = st.slider("BHK", 1, 6, 3)
    sqft = st.number_input("Size (SqFt)", 300, 10000, 1200)
    price = st.number_input("Current Price (Lakhs)", 1.0, 10000.0, 80.0)

with col2:
    year_built = st.slider("Year Built", 1950, 2025, 2016)
    age = 2025 - year_built
    floor_no = st.number_input("Floor No", 0, 100, 2)
    total_floors = st.number_input("Total Floors", 1, 100, 10)
    schools = st.number_input("Nearby Schools", 0, 50, 3)
    hospitals = st.number_input("Nearby Hospitals", 0, 50, 2)
    transport = st.selectbox("Public Transport", ["Low", "Medium", "High"])
    parking = st.selectbox("Parking Space", ["No", "Yes"])
    security = st.selectbox("Security", ["No", "Yes"])

# Feature engineering
school_density = schools / (sqft / 1000)
hospital_density = hospitals / (sqft / 1000)

# -----------------------------------------------------------
# PREDICT
# -----------------------------------------------------------
if st.button("🔍 Predict Now"):

    input_df = pd.DataFrame([{
        "State": state,
        "City": city,
        "Locality": locality,
        "Property_Type": prop_type,
        "BHK": bhk,
        "Size_in_SqFt": sqft,
        "Price_in_Lakhs": price,
        "Year_Built": year_built,
        "Floor_No": floor_no,
        "Total_Floors": total_floors,
        "Age_of_Property": age,
        "Nearby_Schools": schools,
        "Nearby_Hospitals": hospitals,
        "Public_Transport_Accessibility": transport,
        "Parking_Space": parking,
        "Security": security,
        "School_Density_Score": school_density,
        "Hospital_Density_Score": hospital_density,
    }])

    # Fix missing columns
    prepared = prepare_input(input_df.copy(), clf_model)

    # Classification
    pred = clf_model.predict(prepared)[0]
    prob = clf_model.predict_proba(prepared)[0, 1]

    st.subheader("🏷 Investment Recommendation")
    if pred == 1:
        st.success(f"GOOD INVESTMENT ✓ (Confidence: {prob*100:.2f}%)")
    else:
        st.error(f"NOT A GOOD INVESTMENT ✖ (Confidence: {(1-prob)*100:.2f}%)")

    # Regression
    future_price = reg_model.predict(prepared)[0]

    st.subheader("📈 Estimated Price After 5 Years")
    st.metric("Future Price (Lakhs)", f"{future_price:.2f}",
              delta=f"{future_price - price:.2f} Lakhs")

st.markdown("---")
st.write("Built with ❤️ using XGBoost + Streamlit")
