import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
# Get the project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load the trained machine learning model
model_path = BASE_DIR / "models" / "best_ticket_priority_model.pkl"

model = joblib.load(model_path)

# Application title
st.title("IT Support Ticket Priority Prediction")

# Application description
st.write(
    "This application predicts the priority of IT support tickets "
    "using a trained Machine Learning model."
)

st.header("Enter Ticket Information")

# Categorical inputs
impact = st.selectbox(
    "Impact",
    options=[2, 3, 4, 5]
)

urgency = st.selectbox(
    "Urgency",
    options=[1, 2, 3, 4, 5]
)

category = st.selectbox(
    "Category",
    options=[
        "incident",
        "request for information",
        "complaint",
        "request for change"
    ]
)

ci_cat = st.selectbox(
    "Configuration Item Category",
    options=[
        "application",
        "subapplication",
        "computer",
        "storage",
        "hardware",
        "software",
        "database",
        "displaydevice",
        "officeelectronics",
        "networkcomponents",
        "applicationcomponent",
        "Phone"
    ]
)

ci_subcat = st.text_input(
    "Configuration Item Subcategory",
    value="Server Based Application"
)

st.subheader("Ticket Opening Information")

open_year = st.number_input(
    "Opening Year",
    min_value=2012,
    max_value=2026,
    value=2026
)

open_month = st.selectbox(
    "Opening Month",
    options=list(range(1, 13))
)

open_hour = st.slider(
    "Opening Hour",
    min_value=0,
    max_value=23,
    value=10
)

open_day = st.selectbox(
    "Opening Day",
    options=[
        0, 1, 2, 3, 4, 5, 6
    ],
    format_func=lambda x: [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday"
    ][x]
)

st.divider()

if st.button("Predict Ticket Priority"):

    input_data = pd.DataFrame([{
        'Impact': impact,
        'Urgency': str(urgency),
        'Category': category,
        'CI_Cat': ci_cat,
        'CI_Subcat': ci_subcat,
        'Open_Year': open_year,
        'Open_Month': open_month,
        'Open_Hour': open_hour,
        'Open_Day': open_day
    }])

    prediction = model.predict(input_data)[0]

    priority_descriptions = {
        2: "High Priority",
        3: "Moderate Priority",
        4: "Low Priority",
        5: "Very Low Priority"
    }

    st.success(
        f"Predicted Priority: {prediction} - "
        f"{priority_descriptions[prediction]}"
    )

      