
import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import joblib

from pathlib import Path
from datetime import datetime
import plotly.express as px

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="MaternalCare Intelligence",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. PROJECT PATHS
# =========================================================

BASE = Path(__file__).resolve().parent.parent

DATA_PATH = BASE / "data" / "processed" / "maternal_health_cleaned.csv"
MODEL_PATH = BASE / "models" / "maternal_risk_model.joblib"
DB_PATH = BASE / "data" / "maternal_health.db"

FEATURES = [
    "age",
    "systolicbp",
    "diastolicbp",
    "bs",
    "bodytemp",
    "heartrate"
]

DISPLAY_NAMES = {
    "age": "Age",
    "systolicbp": "Systolic BP",
    "diastolicbp": "Diastolic BP",
    "bs": "Blood Sugar",
    "bodytemp": "Body Temperature",
    "heartrate": "Heart Rate"
}

# =========================================================
# 3. PROFESSIONAL UI CSS
# =========================================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

.main-title {
    font-size: clamp(23px, 3vw, 35px);
    font-weight: 800;
    color: #17365D;
    line-height: 1.4;
    overflow-wrap: break-word;
}

.subtitle {
    color: #64748b;
    font-size: 15px;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #edf4fc,
        #f7faff
    );
    border-right: 1px solid #dce6f2;
}

section[data-testid="stSidebar"] h1 {
    color: #17365D;
    font-weight: 800;
}

section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 9px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 12px;
    transition: all 0.2s ease;
    cursor: pointer;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #dceafe;
    border-color: #93baf5;
    transform: translateX(3px);
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: #dceafe;
    border: 1px solid #2563eb;
    color: #1749a5;
    font-weight: 700;
    box-shadow: 0 3px 10px rgba(37,99,235,0.10);
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e2e8f0;
    padding: 16px;
    border-radius: 12px;
}

.stButton button,
.stDownloadButton button {
    border-radius: 8px;
    font-weight: 600;
}

div[data-testid="stDataFrame"] {
    border-radius: 10px;
}

@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# 4. DATABASE SETUP
# =========================================================

def connect_db():
    return sqlite3.connect(DB_PATH)


def setup_database():

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with connect_db() as conn:

        conn.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            age REAL,
            systolicbp REAL,
            diastolicbp REAL,
            bs REAL,
            bodytemp REAL,
            heartrate REAL,
            predicted_category TEXT,
            model_confidence REAL,
            alert_count INTEGER
        )
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS additional_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT,
            age REAL,
            systolicbp REAL,
            diastolicbp REAL,
            bs REAL,
            bodytemp REAL,
            heartrate REAL,
            notes TEXT,
            created_at TEXT
        )
        """)

        conn.commit()


setup_database()


def read_history():

    with connect_db() as conn:
        return pd.read_sql_query(
            "SELECT * FROM prediction_history ORDER BY id DESC",
            conn
        )


def read_additional_records():

    with connect_db() as conn:
        return pd.read_sql_query(
            "SELECT * FROM additional_records ORDER BY id DESC",
            conn
        )

# =========================================================
# 5. LOAD DATASET
# =========================================================

@st.cache_data
def load_dataset():

    if not DATA_PATH.exists():
        return pd.DataFrame()

    data = pd.read_csv(DATA_PATH)

    data.columns = (
        data.columns.str.strip()
        .str.lower()
        .str.replace(" ", "", regex=False)
    )

    return data


df = load_dataset()

# =========================================================
# 6. LOAD ML MODEL
# =========================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None, FEATURES

    saved = joblib.load(MODEL_PATH)

    if isinstance(saved, dict):
        return saved.get("model"), saved.get("features", FEATURES)

    return saved, FEATURES


model, model_features = load_model()

# =========================================================
# 7. INPUT VALIDATION
# =========================================================

def validate_input(values):

    errors = []

    if not 10 <= values["age"] <= 70:
        errors.append("Age should be between 10 and 70.")

    if not 50 <= values["systolicbp"] <= 250:
        errors.append("Systolic BP should be between 50 and 250.")

    if not 30 <= values["diastolicbp"] <= 150:
        errors.append("Diastolic BP should be between 30 and 150.")

    if not 1 <= values["bs"] <= 30:
        errors.append("Blood sugar should be between 1 and 30.")

    if not 90 <= values["bodytemp"] <= 110:
        errors.append("Temperature should be between 90 and 110 °F.")

    if not 30 <= values["heartrate"] <= 220:
        errors.append("Heart rate should be between 30 and 220.")

    return errors

# =========================================================
# 8. STATISTICAL ALERT GENERATION
# =========================================================

def generate_alerts(input_df, prediction):

    alerts = []
    row = input_df.iloc[0]

    if str(prediction).lower() == "high risk":
        alerts.append(
            "The model returned a High Risk category. "
            "A healthcare professional should review this result."
        )

    if row["systolicbp"] >= 140:
        alerts.append("Systolic BP is at or above 140 mmHg.")

    if row["diastolicbp"] >= 90:
        alerts.append("Diastolic BP is at or above 90 mmHg.")

    if row["bs"] >= 7.8:
        alerts.append("Blood sugar is relatively high.")

    if row["bodytemp"] >= 100.4:
        alerts.append("Body temperature is elevated.")

    if row["heartrate"] > 100:
        alerts.append("Heart rate is above 100 bpm.")

    if row["age"] < 18 or row["age"] > 35:
        alerts.append("Age is outside the dashboard's 18–35 reference band.")

    if not df.empty:

        for feature in FEATURES:

            if feature not in df.columns:
                continue

            q1 = df[feature].quantile(0.25)
            q3 = df[feature].quantile(0.75)
            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            if row[feature] < lower or row[feature] > upper:
                alerts.append(
                    f"{DISPLAY_NAMES[feature]} is outside the dataset IQR range."
                )

    return list(dict.fromkeys(alerts))

# =========================================================
# 9. SAVE PREDICTION
# =========================================================

def save_prediction(values, prediction, confidence, alert_count):

    with connect_db() as conn:

        conn.execute("""
        INSERT INTO prediction_history (
            created_at, age, systolicbp, diastolicbp,
            bs, bodytemp, heartrate,
            predicted_category, model_confidence, alert_count
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            values["age"],
            values["systolicbp"],
            values["diastolicbp"],
            values["bs"],
            values["bodytemp"],
            values["heartrate"],
            str(prediction),
            float(confidence),
            int(alert_count)
        ))

        conn.commit()

# =========================================================
# 10. MODEL PREDICTION
# =========================================================

def make_prediction(values):

    if model is None:
        return None, None

    input_df = pd.DataFrame([values])
    input_df = input_df[model_features]

    prediction = model.predict(input_df)[0]

    confidence = 0.0

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_df)[0]
        confidence = float(np.max(probabilities) * 100)

    return prediction, confidence

# =========================================================
# 11. PATIENT GUIDANCE
# =========================================================

def get_patient_guidance(prediction):

    prediction = str(prediction).lower()

    if "high" in prediction:

        return {
            "title": "Prompt Medical Review Recommended",
            "message": """
The machine-learning model has returned a High Risk category.

Suggested next steps:

- Contact your obstetrician or healthcare provider promptly.
- Keep your recent health measurements available.
- Attend the antenatal follow-up appointments recommended by your doctor.
- Do not start, stop or change medicines without medical advice.
- Discuss any unusual symptoms with your healthcare provider.
"""
        }

    elif "mid" in prediction or "medium" in prediction:

        return {
            "title": "Healthcare Provider Review Recommended",
            "message": """
The machine-learning model has returned a Mid Risk category.

Suggested next steps:

- Discuss this result with your healthcare provider.
- Follow your scheduled antenatal check-ups.
- Maintain health measurement records if advised by your doctor.
- Follow your clinician's advice about diet, activity and care.
"""
        }

    else:

        return {
            "title": "Continue Routine Antenatal Care",
            "message": """
The machine-learning model has returned a Low Risk category.

Suggested next steps:

- Continue routine antenatal check-ups.
- Follow your healthcare provider's care plan.
- Keep track of any new or unusual symptoms.
- A Low Risk model output does not guarantee the absence of a health concern.
"""
        }

# =========================================================
# 12. DOCTOR SUMMARY
# =========================================================

def create_doctor_summary(values, prediction, confidence, alerts):

    summary = {
        "Model Output": str(prediction).title(),
        "Model Score (%)": round(float(confidence), 2),
        "Age (years)": values["age"],
        "Systolic BP (mmHg)": values["systolicbp"],
        "Diastolic BP (mmHg)": values["diastolicbp"],
        "Blood Sugar": values["bs"],
        "Body Temperature (F)": values["bodytemp"],
        "Heart Rate (bpm)": values["heartrate"],
        "Statistical Flags": len(alerts),
        "Generated At": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    return pd.DataFrame([summary])

# =========================================================
# 13. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown("## 🏥 MaternalCare")
st.sidebar.caption("INTELLIGENCE PLATFORM")
st.sidebar.markdown("---")
st.sidebar.markdown("### MAIN MENU")

NAVIGATION = {
    "Dashboard": "🏠",
    "Risk Prediction": "🧠",
    "Smart Alerts": "🔔",
    "Prediction History": "📋",
    "Patient Records": "👩‍⚕️",
    "Analytics & Reports": "📊"
}

page = st.sidebar.radio(
    "Choose Section",
    list(NAVIGATION.keys()),
    format_func=lambda item: f"{NAVIGATION[item]}   {item}",
    key="main_navigation",
    label_visibility="collapsed"
)

st.sidebar.markdown("---")

st.sidebar.markdown("""
<div style="
    background:white;
    border:1px solid #dce6f2;
    padding:13px;
    border-radius:10px;
    text-align:center;
">
    <b style="color:#17365D;">MaternalCare Intelligence</b>
    <div style="font-size:11px;color:#64748b;margin-top:5px;">
        Healthcare Data Analytics
    </div>
    <div style="font-size:11px;color:#16a34a;margin-top:7px;">
        ● Application Active
    </div>
</div>
""", unsafe_allow_html=True)

# =========================================================
# 14. DASHBOARD
# =========================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Maternal Healthcare Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Overview of maternal health indicators, '
        'risk categories and analytical insights.</div>',
        unsafe_allow_html=True
    )

    if df.empty:
        st.error("Dataset not found. Check the processed CSV path.")
        st.stop()

    history = read_history()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dataset Records", f"{len(df):,}")
    c2.metric("Average Age", f"{df['age'].mean():.1f} years")
    c3.metric("Average Systolic BP", f"{df['systolicbp'].mean():.1f}")
    c4.metric("Saved Predictions", len(history))

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Risk Category Distribution")

        risk_counts = df["risklevel"].value_counts().reset_index()
        risk_counts.columns = ["Risk Category", "Records"]

        fig = px.pie(
            risk_counts,
            names="Risk Category",
            values="Records",
            hole=0.48,
            title="Distribution of Risk Categories"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.subheader("Age Distribution")

        fig = px.histogram(
            df,
            x="age",
            color="risklevel",
            nbins=20,
            title="Age-wise Risk Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)

    with left:

        st.subheader("Blood Pressure Analysis")

        fig = px.scatter(
            df,
            x="systolicbp",
            y="diastolicbp",
            color="risklevel",
            title="Systolic vs Diastolic BP"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.subheader("Blood Sugar Analysis")

        fig = px.box(
            df,
            x="risklevel",
            y="bs",
            color="risklevel",
            title="Blood Sugar by Risk Category"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.download_button(
        "⬇ Download Dataset CSV",
        df.to_csv(index=False).encode("utf-8"),
        "maternal_health_dataset.csv",
        "text/csv"
    )

# =========================================================
# 15. RISK PREDICTION + PATIENT GUIDANCE + DOCTOR SUMMARY
# =========================================================

elif page == "Risk Prediction":

    st.title("🧠 Maternal Health Risk Prediction")

    st.write(
        "Enter health indicator values to generate an educational "
        "machine-learning estimate."
    )

    if model is None:
        st.error("Model file not found.")
        st.stop()

    with st.form("prediction_form"):

        st.subheader("Patient Health Indicators")

        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.number_input("Age (years)", 10, 70, 25)
            systolicbp = st.number_input("Systolic BP (mmHg)", 50, 250, 120)

        with c2:
            diastolicbp = st.number_input("Diastolic BP (mmHg)", 30, 150, 80)
            bs = st.number_input("Blood Sugar", 1.0, 30.0, 7.0, step=0.1)

        with c3:
            bodytemp = st.number_input("Body Temperature (°F)", 90.0, 110.0, 98.6)
            heartrate = st.number_input("Heart Rate (bpm)", 30, 220, 75)

        submitted = st.form_submit_button(
            "🔍 Analyze Health Indicators",
            use_container_width=True
        )

    if submitted:

        values = {
            "age": age,
            "systolicbp": systolicbp,
            "diastolicbp": diastolicbp,
            "bs": bs,
            "bodytemp": bodytemp,
            "heartrate": heartrate
        }

        errors = validate_input(values)

        if errors:

            for error in errors:
                st.error(error)

        else:

            try:

                prediction, confidence = make_prediction(values)

                alerts = generate_alerts(
                    pd.DataFrame([values]),
                    prediction
                )

                save_prediction(
                    values,
                    prediction,
                    confidence,
                    len(alerts)
                )

                st.session_state["last_prediction"] = {
                    "values": values,
                    "prediction": str(prediction),
                    "confidence": confidence,
                    "alerts": alerts
                }

            except Exception as e:
                st.error(f"Prediction error: {e}")

    result = st.session_state.get("last_prediction")

    if result:

        values = result["values"]
        prediction = result["prediction"]
        confidence = result["confidence"]
        alerts = result["alerts"]

        st.divider()
        st.header("📊 Prediction Result")

        c1, c2 = st.columns(2)

        c1.metric("Model Output", prediction.title())
        c2.metric("Model Score", f"{confidence:.2f}%")

        st.caption(
            "Model score is not a measure of medical certainty."
        )

        if "high" in prediction.lower():
            st.error("Model output: High Risk")

        elif "mid" in prediction.lower() or "medium" in prediction.lower():
            st.warning("Model output: Mid Risk")

        else:
            st.success("Model output: Low Risk")

        # ---------------------------------------------
        # PATIENT GUIDANCE
        # ---------------------------------------------

        st.divider()
        st.header("🩺 Patient Guidance & Precautions")

        guidance = get_patient_guidance(prediction)

        if "high" in prediction.lower():
            st.error(guidance["title"])

        elif "mid" in prediction.lower() or "medium" in prediction.lower():
            st.warning(guidance["title"])

        else:
            st.success(guidance["title"])

        st.markdown(guidance["message"])

        st.info("""
        **Important warning signs:** Severe headache, vision changes,
        vaginal bleeding, seizures, chest pain, difficulty breathing
        or reduced fetal movement require urgent medical assessment.
        Do not wait for a model prediction before seeking care.
        """)

        # ---------------------------------------------
        # DOCTOR REVIEW SUMMARY
        # ---------------------------------------------

        st.divider()
        st.header("👩‍⚕️ Doctor's Review Summary")

        st.write(
            "A structured overview of the entered measurements, "
            "model output and statistical flags for healthcare "
            "professional review."
        )

        doctor_summary = create_doctor_summary(
            values,
            prediction,
            confidence,
            alerts
        )

        st.dataframe(
            doctor_summary,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Parameters Requiring Review")

        if alerts:

            for alert in alerts:
                st.warning(alert)

        else:

            st.success(
                "No configured statistical flags were generated. "
                "This does not rule out a medical concern."
            )

        st.download_button(
            "⬇ Download Doctor Review Summary",
            doctor_summary.to_csv(index=False).encode("utf-8"),
            "doctor_review_summary.csv",
            "text/csv",
            use_container_width=True
        )

        # ---------------------------------------------
        # PATIENT INPUT SUMMARY
        # ---------------------------------------------

        st.divider()
        st.subheader("Patient Health Indicator Summary")

        summary = pd.DataFrame(
            list(values.items()),
            columns=["Health Indicator", "Entered Value"]
        )

        st.dataframe(summary, use_container_width=True)

        # ---------------------------------------------
        # FEATURE IMPORTANCE
        # ---------------------------------------------

        if hasattr(model, "feature_importances_"):

            st.divider()
            st.subheader("Model Feature Importance")

            importance = pd.DataFrame({
                "Feature": model_features,
                "Importance": model.feature_importances_
            }).sort_values("Importance", ascending=False)

            fig = px.bar(
                importance,
                x="Importance",
                y="Feature",
                orientation="h",
                title="Random Forest Feature Importance"
            )

            st.plotly_chart(fig, use_container_width=True)

# =========================================================
# 16. SMART ALERTS
# =========================================================

elif page == "Smart Alerts":

    st.title("🔔 Smart Alert Monitoring Center")

    history = read_history()

    if history.empty:

        st.info("No prediction records yet. Run a prediction first.")

    else:

        total = len(history)
        flagged = int((history["alert_count"] > 0).sum())
        no_flags = total - flagged

        high = int(
            history["predicted_category"]
            .astype(str)
            .str.lower()
            .eq("high risk")
            .sum()
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Analyses", total)
        c2.metric("Flagged Analyses", flagged)
        c3.metric("No Alert Flags", no_flags)
        c4.metric("High Risk Outputs", high)

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            alert_data = pd.DataFrame({
                "Status": ["With Flags", "Without Flags"],
                "Count": [flagged, no_flags]
            })

            fig = px.pie(
                alert_data,
                names="Status",
                values="Count",
                hole=0.5,
                title="Alert Status Distribution"
            )

            st.plotly_chart(fig, use_container_width=True)

        with col2:

            risk_data = history["predicted_category"].value_counts().reset_index()
            risk_data.columns = ["Category", "Count"]

            fig = px.bar(
                risk_data,
                x="Category",
                y="Count",
                color="Category",
                title="Model Output Monitoring"
            )

            st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.subheader("Recent Alert Records")

        flagged_records = history[
            history["alert_count"] > 0
        ].head(20)

        if flagged_records.empty:

            st.success("No statistical alert flags in saved records.")

        else:

            for _, record in flagged_records.iterrows():

                with st.expander(
                    f"Record #{record['id']} | "
                    f"{record['predicted_category']} | "
                    f"{record['created_at']}"
                ):

                    st.write(
                        f"Model score: {record['model_confidence']:.2f}%"
                    )

                    st.write(
                        f"Number of saved flags: {record['alert_count']}"
                    )

                    record_values = pd.DataFrame([{
                        feature: record[feature]
                        for feature in FEATURES
                    }])

                    for alert in generate_alerts(
                        record_values,
                        record["predicted_category"]
                    ):
                        st.warning(alert)

        st.caption(
            "These are statistical and model-output indicators, "
            "not clinically validated medical warnings."
        )

# =========================================================
# 17. PREDICTION HISTORY
# =========================================================

elif page == "Prediction History":

    st.title("📋 Prediction History")

    history = read_history()

    if history.empty:

        st.info("No saved prediction history available.")

    else:

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Predictions", len(history))

        c2.metric(
            "Average Model Score",
            f"{history['model_confidence'].mean():.2f}%"
        )

        c3.metric(
            "Flagged Records",
            int((history["alert_count"] > 0).sum())
        )

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            categories = ["All"] + sorted(
                history["predicted_category"].dropna().unique().tolist()
            )

            selected_category = st.selectbox(
                "Filter by model output",
                categories
            )

        with col2:

            search_id = st.text_input(
                "Search record ID",
                placeholder="Enter record ID"
            )

        filtered = history.copy()

        if selected_category != "All":
            filtered = filtered[
                filtered["predicted_category"] == selected_category
            ]

        if search_id.strip():

            if search_id.isdigit():
                filtered = filtered[
                    filtered["id"] == int(search_id)
                ]
            else:
                st.warning("Enter a numeric record ID.")

        st.subheader("Saved Records")

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇ Download Filtered History",
            filtered.to_csv(index=False).encode("utf-8"),
            "prediction_history.csv",
            "text/csv"
        )

        st.divider()
        st.subheader("Inspect Individual Prediction")

        selected_id = st.selectbox(
            "Choose prediction record",
            history["id"].tolist()
        )

        selected_record = history[
            history["id"] == selected_id
        ].iloc[0]

        a, b, c = st.columns(3)

        a.metric("Model Output", selected_record["predicted_category"])

        b.metric(
            "Model Score",
            f"{selected_record['model_confidence']:.2f}%"
        )

        c.metric(
            "Alert Flags",
            int(selected_record["alert_count"])
        )

        record_values = pd.DataFrame([{
            feature: selected_record[feature]
            for feature in FEATURES
        }])

        st.dataframe(record_values, use_container_width=True)

        with st.expander("View alert details"):

            record_alerts = generate_alerts(
                record_values,
                selected_record["predicted_category"]
            )

            if record_alerts:

                for alert in record_alerts:
                    st.warning(alert)

            else:
                st.success("No configured statistical flags.")

        st.divider()
        st.subheader("Delete Individual Record")

        confirm_delete = st.checkbox(
            f"I confirm deletion of prediction #{selected_id}"
        )

        if st.button(
            "🗑 Delete Selected Prediction",
            disabled=not confirm_delete
        ):

            with connect_db() as conn:

                conn.execute(
                    "DELETE FROM prediction_history WHERE id = ?",
                    (int(selected_id),)
                )

                conn.commit()

            st.success("Selected prediction deleted.")
            st.rerun()

# =========================================================
# 18. PATIENT RECORDS
# =========================================================

elif page == "Patient Records":

    st.title("👩‍⚕️ Patient Records Management")

    st.write(
        "Manage separate demonstration records. "
        "These records are not added to the original training dataset."
    )

    with st.form("patient_record_form"):

        st.subheader("Add New Record")

        patient_name = st.text_input("Patient Name")

        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.number_input("Age", 10, 70, 25)
            systolicbp = st.number_input("Systolic BP", 50, 250, 120)

        with c2:
            diastolicbp = st.number_input("Diastolic BP", 30, 150, 80)
            bs = st.number_input("Blood Sugar", 1.0, 30.0, 7.0)

        with c3:
            bodytemp = st.number_input(
                "Body Temperature °F", 90.0, 110.0, 98.6
            )
            heartrate = st.number_input("Heart Rate", 30, 220, 75)

        notes = st.text_area("Additional Notes")

        save_record = st.form_submit_button(
            "➕ Save Patient Record",
            use_container_width=True
        )

    if save_record:

        if not patient_name.strip():

            st.error("Please enter a patient name.")

        else:

            with connect_db() as conn:

                conn.execute("""
                INSERT INTO additional_records (
                    patient_name, age, systolicbp,
                    diastolicbp, bs, bodytemp,
                    heartrate, notes, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    patient_name.strip(),
                    age,
                    systolicbp,
                    diastolicbp,
                    bs,
                    bodytemp,
                    heartrate,
                    notes,
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                ))

                conn.commit()

            st.success("Patient record saved successfully.")
            st.rerun()

    st.divider()
    st.subheader("Saved Patient Records")

    records = read_additional_records()

    if records.empty:

        st.info("No additional patient records saved yet.")

    else:

        st.metric("Total Additional Records", len(records))

        st.dataframe(
            records,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇ Download Patient Records",
            records.to_csv(index=False).encode("utf-8"),
            "patient_records.csv",
            "text/csv"
        )

    st.divider()
    st.subheader("Original Dataset Records")

    if not df.empty:
        st.dataframe(df.head(50), use_container_width=True)

# =========================================================
# 19. ANALYTICS & REPORTS
# =========================================================

elif page == "Analytics & Reports":

    st.title("📊 Analytics & Reports")

    if df.empty:
        st.error("Dataset not found.")
        st.stop()

    st.subheader("Descriptive Statistics")

    st.dataframe(
        df[FEATURES].describe().round(2),
        use_container_width=True
    )

    st.divider()

    st.subheader("Risk-wise Health Indicator Analysis")

    risk_summary = (
        df.groupby("risklevel")[FEATURES]
        .mean()
        .round(2)
    )

    st.dataframe(risk_summary, use_container_width=True)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Correlation Heatmap")

        correlation = df[FEATURES].corr()

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            aspect="auto",
            title="Health Indicator Correlation"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        st.subheader("Risk Category Comparison")

        feature_choice = st.selectbox(
            "Select health indicator",
            FEATURES,
            format_func=lambda x: DISPLAY_NAMES[x]
        )

        fig = px.box(
            df,
            x="risklevel",
            y=feature_choice,
            color="risklevel",
            title=f"{DISPLAY_NAMES[feature_choice]} by Risk Category"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Feature Importance")

    if model is not None and hasattr(model, "feature_importances_"):

        importance = pd.DataFrame({
            "Feature": model_features,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=False)

        fig = px.bar(
            importance,
            x="Feature",
            y="Importance",
            color="Importance",
            title="Model Feature Importance"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(importance, use_container_width=True)

    else:

        st.info("Feature importance is unavailable for this model.")

    st.divider()
    st.subheader("Download Analytics Reports")

    st.download_button(
        "⬇ Download Cleaned Dataset",
        df.to_csv(index=False).encode("utf-8"),
        "maternal_health_cleaned.csv",
        "text/csv"
    )

    st.download_button(
        "⬇ Download Risk-wise Summary",
        risk_summary.to_csv().encode("utf-8"),
        "risk_wise_summary.csv",
        "text/csv"
    )

    st.download_button(
        "⬇ Download Correlation Report",
        df[FEATURES].corr().to_csv().encode("utf-8"),
        "correlation_report.csv",
        "text/csv"
    )

    history = read_history()

    if not history.empty:

        st.download_button(
            "⬇ Download Prediction History",
            history.to_csv(index=False).encode("utf-8"),
            "prediction_history_report.csv",
            "text/csv"
        )

# =========================================================
# 20. FOOTER
# =========================================================

st.divider()

st.caption(
    "MaternalCare Intelligence | Healthcare Data Analytics Project"
)

st.caption(
    "Educational and analytical use only. Model outputs and statistical "
    "flags are not medical diagnoses or clinically validated warnings. "
    "Consult qualified healthcare professionals for medical decisions."
)
