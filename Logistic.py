
import streamlit as st
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Email Spam Detection",
    page_icon="📧",
    layout="centered"
)

# Load trained model
model = joblib.load("spam_model.pkl")

# Application title
st.title("📧 Email Spam Detection")
st.subheader("Logistic Regression Model")

st.write("Check whether an email is Spam or Not Spam.")

st.divider()

# User input
st.subheader("Enter Email Features")

free = st.selectbox(
    'Does email contain "Free"?',
    options=[0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

offer = st.selectbox(
    'Does email contain "Offer"?',
    options=[0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

win = st.selectbox(
    'Does email contain "Win"?',
    options=[0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

# Prediction button
if st.button("Predict Email", type="primary"):

    # Create input DataFrame
    new_email = pd.DataFrame({
        'Contains Free': [free],
        'Contains Offer': [offer],
        'Contains Win': [win]
    })

    # Model prediction
    prediction = model.predict(new_email)

    # Display result
    st.divider()

    if prediction[0] == 1:
        st.error("🚨 Email is SPAM!")
    else:
        st.success("✅ Email is NOT SPAM!")

    # Show input values
    st.write("### Input Features")
    st.dataframe(new_email, use_container_width=True)

st.divider()

st.caption("Powered by Python | Pandas | Scikit-learn | Streamlit")
