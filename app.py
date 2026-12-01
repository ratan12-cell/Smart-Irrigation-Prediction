
import os
from datetime import datetime

import streamlit as st
import pandas as pd
import joblib


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart Irrigation | AI Dashboard",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. LOAD MODEL AND DATA
# ==========================================

MODEL_PATH = "models/best_model.pkl"
DATASET_PATH = "dataset/irrigation.csv"
RESULTS_PATH = "models/model_comparison.csv"
HISTORY_PATH = "models/prediction_history.csv"

os.makedirs("models", exist_ok=True)

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Please run train_model.py first.")
    st.stop()

if not os.path.exists(DATASET_PATH):
    st.error("Dataset not found. Please check dataset/irrigation.csv.")
    st.stop()

model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATASET_PATH)


# ==========================================
# 3. CUSTOM MODERN CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f4f8f5;
    color: #18352a;
}

[data-testid="stHeader"] {
    background: rgba(244, 248, 245, 0.9);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: #123d2c;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #d6e9dd !important;
}

/* Headings */

h1, h2, h3, h4 {
    color: #174b35 !important;
    font-weight: 700 !important;
}

p, label, .stMarkdown {
    color: #40594c;
}

/* Hero section */

.hero {
    background: linear-gradient(120deg, #123d2c, #23734b);
    padding: 35px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 10px 30px rgba(18, 61, 44, 0.12);
}

.hero h1 {
    color: white !important;
    font-size: 34px;
    margin-bottom: 8px;
}

.hero p {
    color: #d9eee1 !important;
    font-size: 15px;
    margin-bottom: 0;
}

/* Metric cards */

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e0ebe3;
    padding: 22px;
    border-radius: 16px;
    box-shadow: 0 4px 15px rgba(20, 70, 45, 0.04);
}

[data-testid="stMetricLabel"] {
    color: #688071 !important;
}

[data-testid="stMetricValue"] {
    color: #174b35 !important;
    font-weight: 800;
}

/* Form and inputs */

[data-testid="stForm"] {
    background: white;
    padding: 25px;
    border: 1px solid #e0ebe3;
    border-radius: 18px;
}

[data-testid="stWidgetLabel"] {
    color: #244b36 !important;
    font-weight: 600;
}

.stSelectbox div[data-baseweb="select"],
.stNumberInput input {
    border-radius: 10px !important;
}

/* Buttons */

.stButton > button,
.stFormSubmitButton > button {
    background: #16834b;
    color: white !important;
    border: none;
    border-radius: 11px;
    padding: 12px 20px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #11683b;
    border: none;
    transform: translateY(-1px);
}

/* Result cards */

.result-success {
    background: #e6f7ec;
    border: 1px solid #a8dfb8;
    border-left: 6px solid #16a34a;
    border-radius: 15px;
    padding: 22px;
    color: #14532d;
}

.result-warning {
    background: #fff4e5;
    border: 1px solid #f5d19b;
    border-left: 6px solid #e59b22;
    border-radius: 15px;
    padding: 22px;
    color: #814b0b;
}

.result-success h3,
.result-warning h3 {
    color: inherit !important;
    margin-top: 0;
}

/* Tables */

[data-testid="stDataFrame"] {
    border: 1px solid #e0ebe3;
    border-radius: 13px;
    overflow: hidden;
}

/* Section heading */

.section-label {
    color: #16834b;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.small-note {
    color: #718579;
    font-size: 13px;
}

/* Download button */

.stDownloadButton button {
    background: #174b35;
    color: white !important;
    border-radius: 10px;
    border: none;
}

/* Alerts */

[data-testid="stAlert"] p {
    color: inherit !important;
}

hr {
    border-color: #e0ebe3;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 🌱 GreenMind")

    st.caption("SMART AGRICULTURE PLATFORM")

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Go to",
        [
            "Dashboard",
            "Irrigation Prediction",
            "Model Performance",
            "Prediction History"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### About Project")

    st.write(
        "An intelligent irrigation recommendation "
        "system powered by Machine Learning."
    )

    st.divider()

    st.caption("Developed with Python & Streamlit")


# ==========================================
# 5. HERO HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <p>SMART AGRICULTURE • MACHINE LEARNING</p>
    <h1>🌱 Smart Irrigation System</h1>
    <p>
        Make smarter irrigation decisions using crop and
        environmental data.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 6. LOAD DASHBOARD DATA
# ==========================================

if os.path.exists(HISTORY_PATH):
    history = pd.read_csv(HISTORY_PATH)
else:
    history = pd.DataFrame()

if os.path.exists(RESULTS_PATH):
    results = pd.read_csv(RESULTS_PATH)
else:
    results = pd.DataFrame()


# ==========================================
# 7. DASHBOARD PAGE
# ==========================================

if page == "Dashboard":

    st.markdown('<p class="section-label">OVERVIEW</p>',
                unsafe_allow_html=True)

    st.header("Dashboard Overview")

    total_predictions = len(history)

    irrigation_count = 0
    if total_predictions > 0 and "Prediction" in history.columns:
        irrigation_count = (
            history["Prediction"]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("yes")
            .sum()
        )

    best_model_name = "Not available"
    best_accuracy = 0

    if not results.empty and "Accuracy" in results.columns:
        best = results.loc[results["Accuracy"].idxmax()]
        best_model_name = str(best["Model"])
        best_accuracy = float(best["Accuracy"])

    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.metric("Total Predictions", total_predictions)

    with m2:
        st.metric("Irrigation Required", int(irrigation_count))

    with m3:
        st.metric("Best Model", best_model_name)

    with m4:
        st.metric("Model Accuracy", f"{best_accuracy:.2f}%")

    st.divider()

    left, right = st.columns([1.3, 1])

    with left:
        st.subheader("🌿 About Smart Irrigation")

        st.write(
            "This application uses Machine Learning to predict "
            "whether crops require irrigation based on "
            "environmental and soil conditions."
        )

        st.write(
            "Enter crop information and sensor readings to "
            "receive an irrigation recommendation."
        )

        st.info(
            "The current application uses manually entered "
            "values and is not connected to physical IoT sensors."
        )

    with right:
        st.subheader("⚙️ System Information")

        st.markdown("""
        - **Platform:** Streamlit
        - **Language:** Python
        - **ML Library:** Scikit-learn
        - **Prediction:** Classification
        - **Dataset:** Irrigation CSV
        """)

    if not results.empty and "Accuracy" in results.columns:
        st.divider()
        st.subheader("📊 Model Accuracy")

        chart_data = results.set_index("Model")[["Accuracy"]]
        st.bar_chart(chart_data)


# ==========================================
# 8. IRRIGATION PREDICTION PAGE
# ==========================================

elif page == "Irrigation Prediction":

    st.markdown('<p class="section-label">AI PREDICTION ENGINE</p>',
                unsafe_allow_html=True)

    st.header("💧 Irrigation Prediction")

    st.write(
        "Enter your crop and environmental conditions "
        "to get an irrigation recommendation."
    )

    with st.form("irrigation_form"):

        st.subheader("🌾 Crop Information")

        col1, col2 = st.columns(2)

        with col1:
            crop = st.selectbox(
                "Select Crop",
                sorted(df["Crop"].dropna().unique())
            )

            dap = st.number_input(
                "Days After Planting (DAP)",
                min_value=0,
                max_value=365,
                value=30
            )

        with col2:
            growth_stage = st.selectbox(
                "Growth Stage",
                sorted(df["Growth_Stage"].dropna().unique())
            )

            temperature = st.number_input(
                "Temperature (°C)",
                min_value=0,
                max_value=60,
                value=25
            )

        st.divider()

        st.subheader("🌦️ Environmental Conditions")

        col3, col4, col5 = st.columns(3)

        with col3:
            humidity = st.number_input(
                "Humidity (%)",
                min_value=0,
                max_value=100,
                value=60
            )

        with col4:
            soil_moisture = st.number_input(
                "Soil Moisture (%)",
                min_value=0,
                max_value=100,
                value=40
            )

        with col5:
            rainfall = st.number_input(
                "Rainfall (mm)",
                min_value=0,
                max_value=500,
                value=5
            )

        st.divider()

        submitted = st.form_submit_button(
            "💧 Predict Irrigation",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "Crop": crop,
            "DAP": dap,
            "Growth_Stage": growth_stage,
            "Temperature": temperature,
            "Humidity": humidity,
            "Soil_Moisture": soil_moisture,
            "Rainfall": rainfall
        }])

        prediction = model.predict(input_data)[0]

        history_data = input_data.copy()

        history_data["Prediction"] = prediction

        history_data["Timestamp"] = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        if os.path.exists(HISTORY_PATH):
            history_data.to_csv(
                HISTORY_PATH,
                mode="a",
                header=False,
                index=False
            )
        else:
            history_data.to_csv(
                HISTORY_PATH,
                index=False
            )

        st.session_state["last_prediction"] = str(prediction)
        st.session_state["last_input"] = input_data

        st.divider()

        st.subheader("🎯 Prediction Result")

        if str(prediction).strip().lower() == "yes":

            st.markdown("""
            <div class="result-success">
                <h3>💧 Irrigation Needed!</h3>
                <p>
                    The Machine Learning model predicts that
                    irrigation is required for the selected conditions.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-warning">
                <h3>🌱 Irrigation Not Needed!</h3>
                <p>
                    The Machine Learning model predicts that
                    irrigation is not required for the selected conditions.
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        st.subheader("📋 Input Sensor Details")

        st.dataframe(
            input_data,
            use_container_width=True,
            hide_index=True
        )

        st.success("Prediction saved successfully!")


# ==========================================
# 9. MODEL PERFORMANCE PAGE
# ==========================================

elif page == "Model Performance":

    st.markdown('<p class="section-label">MODEL ANALYTICS</p>',
                unsafe_allow_html=True)

    st.header("📊 Machine Learning Performance")

    if not results.empty:

        st.subheader("Algorithm Comparison")

        st.dataframe(
            results.round(2),
            use_container_width=True,
            hide_index=True
        )

        if "Accuracy" in results.columns:

            best = results.loc[results["Accuracy"].idxmax()]

            c1, c2 = st.columns(2)

            with c1:
                st.metric(
                    "Best Algorithm",
                    str(best["Model"])
                )

            with c2:
                st.metric(
                    "Best Accuracy",
                    f"{best['Accuracy']:.2f}%"
                )

        if "Accuracy" in results.columns:

            st.divider()
            st.subheader("📈 Accuracy Comparison")

            st.bar_chart(
                results.set_index("Model")[["Accuracy"]]
            )

    else:
        st.warning(
            "Model comparison file not found. "
            "Please run evaluate_model.py first."
        )

    accuracy_graph = "models/accuracy_comparison.png"

    if os.path.exists(accuracy_graph):
        st.divider()
        st.subheader("Model Accuracy Chart")
        st.image(accuracy_graph, use_container_width=True)

    confusion_graph = "models/confusion_matrix.png"

    if os.path.exists(confusion_graph):
        st.divider()
        st.subheader("Confusion Matrix")
        st.image(confusion_graph, use_container_width=True)


# ==========================================
# 10. PREDICTION HISTORY PAGE
# ==========================================

elif page == "Prediction History":

    st.markdown('<p class="section-label">PREDICTION RECORDS</p>',
                unsafe_allow_html=True)

    st.header("📜 Prediction History")

    if not history.empty:

        total = len(history)

        irrigation_count = (
            history["Prediction"]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("yes")
            .sum()
        )

        not_required = total - irrigation_count

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric("Total Predictions", total)

        with c2:
            st.metric("Irrigation Needed", int(irrigation_count))

        with c3:
            st.metric("Not Needed", int(not_required))

        st.divider()

        st.subheader("All Prediction Records")

        st.dataframe(
            history.sort_index(ascending=False),
            use_container_width=True,
            hide_index=True
        )

        csv_data = history.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download Prediction History",
            data=csv_data,
            file_name="irrigation_prediction_history.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No prediction history available yet. "
            "Make your first prediction!"
        )


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="text-align:center; padding:15px;">
    <p style="color:#668071; font-size:13px;">
        🌱 <b>GreenMind Smart Irrigation System</b>
        <br>
        Powered by Machine Learning | Built with Python & Streamlit
    </p>
</div>
""", unsafe_allow_html=True)
