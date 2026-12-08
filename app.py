
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Customer Purchase Prediction",
    page_icon="🛍️",
    layout="wide"
)

# Load trained model
model = joblib.load("customer_purchase_model.pkl")
feature_names = joblib.load("feature_names.pkl")

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: #F8FAFC;
}
h1, h2, h3 {
    color: #E2E8F0;
}
[data-testid="stMetric"] {
    background-color: #1E293B;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #334155;
}
.stButton > button {
    background-color: #6366F1;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px;
    font-weight: bold;
}
.stButton > button:hover {
    background-color: #4F46E5;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("🛍️ Customer Purchase Prediction")
st.caption("Machine Learning | Random Forest Classifier")
st.write(
    "Analyze website visitor behaviour and estimate "
    "the likelihood of a purchase."
)

st.divider()

# Dashboard metrics
col1, col2, col3 = st.columns(3)

col1.metric("Model", "Random Forest")
col2.metric("Test Accuracy", "89.90%")
col3.metric("Dataset Size", "12,330")

st.divider()

# Input section
st.header("📊 Visitor Behaviour")

st.write("Enter the visitor's browsing information below.")

with st.form("prediction_form"):

    left, right = st.columns(2)

    with left:
        st.subheader("Page Activity")

        administrative = st.number_input(
            "Administrative Pages", min_value=0, value=0
        )
        administrative_duration = st.number_input(
            "Administrative Duration", min_value=0.0, value=0.0
        )
        informational = st.number_input(
            "Informational Pages", min_value=0, value=0
        )
        informational_duration = st.number_input(
            "Informational Duration", min_value=0.0, value=0.0
        )
        product_related = st.number_input(
            "Product Related Pages", min_value=0, value=5
        )
        product_duration = st.number_input(
            "Product Related Duration", min_value=0.0, value=100.0
        )
        page_values = st.number_input(
            "Page Value", min_value=0.0, value=0.0
        )

    with right:
        st.subheader("Visitor Details")

        bounce_rates = st.number_input(
            "Bounce Rate", min_value=0.0, max_value=1.0, value=0.02
        )
        exit_rates = st.number_input(
            "Exit Rate", min_value=0.0, max_value=1.0, value=0.05
        )
        special_day = st.number_input(
            "Special Day", min_value=0.0, max_value=1.0, value=0.0
        )
        operating_system = st.number_input(
            "Operating System", min_value=1, value=2
        )
        browser = st.number_input(
            "Browser", min_value=1, value=2
        )
        region = st.number_input(
            "Region", min_value=1, value=1
        )
        traffic_type = st.number_input(
            "Traffic Type", min_value=1, value=2
        )

    st.subheader("Session Information")

    month = st.selectbox(
        "Month",
        ["Jan", "Feb", "Mar", "Apr", "May", "June",
         "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    )

    visitor_type = st.selectbox(
        "Visitor Type",
        ["Returning_Visitor", "New_Visitor", "Other"]
    )

    weekend = st.selectbox(
        "Weekend",
        ["No", "Yes"]
    )

    submitted = st.form_submit_button(
        "🔍 Predict Purchase",
        use_container_width=True
    )

# Prediction
if submitted:

    input_data = pd.DataFrame([{
        "Administrative": administrative,
        "Administrative_Duration": administrative_duration,
        "Informational": informational,
        "Informational_Duration": informational_duration,
        "ProductRelated": product_related,
        "ProductRelated_Duration": product_duration,
        "BounceRates": bounce_rates,
        "ExitRates": exit_rates,
        "PageValues": page_values,
        "SpecialDay": special_day,
        "OperatingSystems": operating_system,
        "Browser": browser,
        "Region": region,
        "TrafficType": traffic_type,
        "Weekend": 1 if weekend == "Yes" else 0,
        "Month": month,
        "VisitorType": visitor_type
    }])

    input_data = pd.get_dummies(
        input_data,
        columns=["Month", "VisitorType"]
    )

    input_data = input_data.reindex(
        columns=feature_names,
        fill_value=0
    )

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.divider()
    st.header("📈 Prediction Results")

    result_col, probability_col = st.columns(2)

    with result_col:
        if prediction == 1:
            st.success("Likely to Purchase 🛒")
        else:
            st.info("Unlikely to Purchase")

    with probability_col:
        st.metric(
            "Purchase Probability",
            f"{probability * 100:.2f}%"
        )

    st.progress(float(probability))

    st.caption(
        "Prediction generated using the trained Random Forest model. "
        "This is an estimate, not a guarantee."
    )

st.divider()

st.caption("Customer Purchase Prediction System | AI/ML Portfolio Project")
