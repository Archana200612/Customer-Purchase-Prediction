
import streamlit as st
import pandas as pd
import joblib
import json
import os
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Customer Purchase Prediction",
    page_icon="🛍️",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.main {
    background-color: #f7f5ff;
}
h1 {
    color: #5426a8;
}
h2, h3 {
    color: #6536b5;
}
.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e5ddf7;
}
.stButton > button {
    background-color: #7042c5;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 25px;
    font-weight: bold;
}
.stButton > button:hover {
    background-color: #5426a8;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------

MODEL_PATH = "models/best_model.pkl"
INFO_PATH = "models/best_model_info.json"

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Please run train_model.py first.")
    st.stop()

model = joblib.load(MODEL_PATH)

if os.path.exists(INFO_PATH):
    with open(INFO_PATH, "r") as file:
        model_info = json.load(file)
else:
    model_info = {"best_model": "Random Forest", "f1_score": 0}

# ---------------- HEADER ----------------

st.title("🛍️ Customer Purchase Prediction")
st.write(
    "An intelligent machine learning application "
    "to predict whether an online visitor will make a purchase."
)

st.divider()

# ---------------- SIDEBAR ----------------

st.sidebar.title("📊 Navigation")

page = st.sidebar.radio(
    "Select Dashboard",
    [
        "Home",
        "Purchase Prediction",
        "Model Performance",
        "About Project"
    ]
)

# ---------------- HOME PAGE ----------------

if page == "Home":

    st.subheader("Dashboard Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Dataset Records", "12,205")

    with col2:
        st.metric("Best Model", model_info["best_model"])

    with col3:
        st.metric(
            "Best F1 Score",
            f"{model_info['f1_score'] * 100:.2f}%"
        )

    st.divider()

    st.subheader("Project Features")

    col1, col2 = st.columns(2)

    with col1:
        st.info("📌 Customer Purchase Prediction")
        st.info("📌 Purchase Probability Analysis")

    with col2:
        st.info("📌 Machine Learning Model Comparison")
        st.info("📌 Customer Behaviour Analysis")

    st.success(
        "The machine learning model is loaded and ready for predictions!"
    )

# ---------------- PREDICTION PAGE ----------------

elif page == "Purchase Prediction":

    st.subheader("Enter Customer Browsing Details")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            administrative = st.number_input(
                "Administrative Pages",
                min_value=0,
                value=0
            )

            administrative_duration = st.number_input(
                "Administrative Duration",
                min_value=0.0,
                value=0.0
            )

            informational = st.number_input(
                "Informational Pages",
                min_value=0,
                value=0
            )

            informational_duration = st.number_input(
                "Informational Duration",
                min_value=0.0,
                value=0.0
            )

            product_related = st.number_input(
                "Product Related Pages",
                min_value=0,
                value=1
            )

            product_duration = st.number_input(
                "Product Related Duration",
                min_value=0.0,
                value=0.0
            )

            bounce_rate = st.number_input(
                "Bounce Rate",
                min_value=0.0,
                max_value=1.0,
                value=0.2
            )

            exit_rate = st.number_input(
                "Exit Rate",
                min_value=0.0,
                max_value=1.0,
                value=0.2
            )

            page_values = st.number_input(
                "Page Values",
                min_value=0.0,
                value=0.0
            )

        with col2:

            special_day = st.number_input(
                "Special Day",
                min_value=0.0,
                max_value=1.0,
                value=0.0
            )

            month = st.selectbox(
                "Month",
                [
                    "Jan", "Feb", "Mar", "Apr",
                    "May", "June", "Jul", "Aug",
                    "Sep", "Oct", "Nov", "Dec"
                ]
            )

            operating_system = st.selectbox(
                "Operating System",
                [1, 2, 3, 4, 5, 6, 7, 8]
            )

            browser = st.selectbox(
                "Browser",
                list(range(1, 14))
            )

            region = st.selectbox(
                "Region",
                list(range(1, 10))
            )

            traffic_type = st.selectbox(
                "Traffic Type",
                list(range(1, 21))
            )

            visitor_type = st.selectbox(
                "Visitor Type",
                [
                    "Returning_Visitor",
                    "New_Visitor",
                    "Other"
                ]
            )

            weekend = st.selectbox(
                "Weekend",
                [False, True]
            )

        submitted = st.form_submit_button(
            "Predict Purchase"
        )

    if submitted:

        input_data = pd.DataFrame([{
            "Administrative": administrative,
            "Administrative_Duration": administrative_duration,
            "Informational": informational,
            "Informational_Duration": informational_duration,
            "ProductRelated": product_related,
            "ProductRelated_Duration": product_duration,
            "BounceRates": bounce_rate,
            "ExitRates": exit_rate,
            "PageValues": page_values,
            "SpecialDay": special_day,
            "Month": month,
            "OperatingSystems": operating_system,
            "Browser": browser,
            "Region": region,
            "TrafficType": traffic_type,
            "VisitorType": visitor_type,
            "Weekend": weekend
        }])

        try:

            prediction = model.predict(input_data)[0]

            probability = model.predict_proba(
                input_data
            )[0][1]

            st.divider()

            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            with col1:

                if prediction == 1:
                    st.success(
                        "🎉 Customer is likely to make a purchase!"
                    )
                else:
                    st.warning(
                        "Customer is unlikely to make a purchase."
                    )

            with col2:

                st.metric(
                    "Purchase Probability",
                    f"{probability * 100:.2f}%"
                )

            st.progress(float(probability))

        except Exception as e:

            st.error(f"Prediction error: {e}")

# ---------------- MODEL PERFORMANCE ----------------

elif page == "Model Performance":

    st.subheader("Machine Learning Model Comparison")

    comparison_path = "models/model_comparison.csv"

    if os.path.exists(comparison_path):

        results = pd.read_csv(comparison_path)

        st.dataframe(
            results,
            use_container_width=True
        )

        st.subheader("Accuracy Comparison")

        fig, ax = plt.subplots()

        ax.bar(
            results["Model"],
            results["Accuracy"] * 100
        )

        ax.set_ylabel("Accuracy (%)")
        ax.set_xlabel("Machine Learning Models")
        ax.set_title("Model Accuracy Comparison")

        plt.xticks(rotation=15)

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("F1 Score Comparison")

        fig, ax = plt.subplots()

        ax.bar(
            results["Model"],
            results["F1 Score"] * 100
        )

        ax.set_ylabel("F1 Score (%)")
        ax.set_title("F1 Score Comparison")

        plt.xticks(rotation=15)

        st.pyplot(fig)
        plt.close(fig)

    else:

        st.warning("Model comparison file not found.")

# ---------------- ABOUT PROJECT ----------------

elif page == "About Project":

    st.subheader("About the Project")

    st.write("""
    Customer Purchase Prediction is a machine learning
    project that predicts whether an online visitor
    will purchase a product based on browsing behaviour.

    **Dataset:** Online Shoppers Purchasing Intention

    **Algorithms Used:**
    - Logistic Regression
    - Decision Tree
    - Random Forest

    **Best Algorithm:** Random Forest

    **Best Accuracy:** 89.02%

    **Technologies Used:**
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    - Streamlit
    """)

    st.success(
        "Developed as a Predictive Modeling Using "
        "Machine Learning project."
    )

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Customer Purchase Prediction | Machine Learning Project"
)
