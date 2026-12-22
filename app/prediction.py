
import streamlit as st
import pandas as pd
import joblib
import sqlite3
import plotly.express as px

from pathlib import Path
from datetime import datetime

# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="Maternal Healthcare Intelligence",
    page_icon="🏥",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "maternal_risk_model.joblib"
DATA_PATH = BASE_DIR / "data" / "processed" / "maternal_health_cleaned.csv"
DB_PATH = BASE_DIR / "data" / "maternal_health.db"

st.title("🏥 Maternal Healthcare Intelligence")
st.caption("Interactive analytics and machine-learning exploration")

# ---------------- DATABASE FUNCTIONS ----------------

def get_connection():
    return sqlite3.connect(DB_PATH)

def save_prediction(record):

    connection = get_connection()

    connection.execute("""
        INSERT INTO prediction_history (
            created_at, age, systolicbp, diastolicbp,
            bs, bodytemp, heartrate,
            predicted_category, model_confidence, alert_count
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        record["created_at"],
        record["age"],
        record["systolicbp"],
        record["diastolicbp"],
        record["bs"],
        record["bodytemp"],
        record["heartrate"],
        record["predicted_category"],
        record["model_confidence"],
        record["alert_count"]
    ))

    connection.commit()
    connection.close()


def load_history():

    connection = get_connection()

    history = pd.read_sql_query("""
        SELECT * FROM prediction_history
        ORDER BY id DESC
    """, connection)

    connection.close()

    return history


# ---------------- LOAD MODEL AND DATA ----------------

if not MODEL_PATH.exists() or not DATA_PATH.exists():
    st.error("Model or cleaned dataset is missing.")
    st.stop()

if not DB_PATH.exists():
    st.error("Database not found. Run the database setup scripts first.")
    st.stop()

saved = joblib.load(MODEL_PATH)

model = saved["model"]
features = saved["features"]

df = pd.read_csv(DATA_PATH)

# ---------------- NAVIGATION ----------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Section",
    ["Prediction Simulator", "Prediction History"]
)

# ==================================================
# PAGE 1: PREDICTION SIMULATOR
# ==================================================

if page == "Prediction Simulator":

    st.header("1. Health Indicator Simulator")

    left, right = st.columns(2)

    with left:

        age = st.slider("Age (years)", 10, 70, 25)

        systolicbp = st.number_input(
            "Systolic Blood Pressure",
            50.0, 250.0, 120.0
        )

        diastolicbp = st.number_input(
            "Diastolic Blood Pressure",
            30.0, 150.0, 80.0
        )

    with right:

        bs = st.number_input(
            "Blood Sugar (dataset scale)",
            1.0, 30.0, 6.0
        )

        bodytemp = st.number_input(
            "Body Temperature (dataset scale)",
            90.0, 110.0, 98.6
        )

        heartrate = st.number_input(
            "Heart Rate (beats/minute)",
            30.0, 220.0, 76.0
        )

    st.divider()

    if st.button("Run Complete Analysis", type="primary"):

        input_df = pd.DataFrame([{
            "age": age,
            "systolicbp": systolicbp,
            "diastolicbp": diastolicbp,
            "bs": bs,
            "bodytemp": bodytemp,
            "heartrate": heartrate
        }])[features]

        prediction = model.predict(input_df)[0]

        probabilities = model.predict_proba(input_df)[0]

        confidence = max(probabilities) * 100

        # Data validation alerts
        alerts = []

        for feature in features:

            value = input_df.iloc[0][feature]

            minimum = df[feature].min()
            maximum = df[feature].max()

            q1 = df[feature].quantile(0.25)
            q3 = df[feature].quantile(0.75)
            iqr = q3 - q1

            if value < minimum or value > maximum:

                alerts.append(
                    f"{feature}: Outside observed dataset range."
                )

            elif value < q1 - 1.5 * iqr or value > q3 + 1.5 * iqr:

                alerts.append(
                    f"{feature}: Statistical outlier compared with dataset."
                )

        if prediction == "High Risk":

            alerts.append(
                "Model returned the High Risk category."
            )

        # Save record permanently
        record = {
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "age": age,
            "systolicbp": systolicbp,
            "diastolicbp": diastolicbp,
            "bs": bs,
            "bodytemp": bodytemp,
            "heartrate": heartrate,
            "predicted_category": prediction,
            "model_confidence": round(confidence, 2),
            "alert_count": len(alerts)
        }

        save_prediction(record)

        st.success("Analysis completed and permanently saved!")

        # Prediction result
        st.header("2. Prediction Results")

        c1, c2 = st.columns(2)

        c1.metric("Model Estimated Category", prediction)

        c2.metric("Model Confidence", f"{confidence:.2f}%")

        probability_df = pd.DataFrame({
            "Category": model.classes_,
            "Model Score (%)": probabilities * 100
        })

        fig = px.bar(
            probability_df,
            x="Category",
            y="Model Score (%)",
            color="Category",
            title="Model Score Distribution",
            range_y=[0, 100]
        )

        st.plotly_chart(fig, use_container_width=True)

        # Alerts
        st.header("3. Data Intelligence Alerts")

        if alerts:

            for alert in alerts:
                st.warning(alert)

        else:

            st.success("No dataset-based anomaly flags generated.")

        # Comparison
        st.header("4. Input vs Dataset Average")

        comparison = pd.DataFrame({
            "Feature": features,
            "Entered Value": [
                input_df.iloc[0][f] for f in features
            ],
            "Dataset Average": [
                df[f].mean() for f in features
            ]
        })

        st.dataframe(
            comparison.round(2),
            use_container_width=True,
            hide_index=True
        )

        # Feature importance
        st.header("5. Model Feature Importance")

        importance = pd.DataFrame({
            "Feature": features,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=True)

        fig2 = px.bar(
            importance,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Model Feature Importance"
        )

        st.plotly_chart(fig2, use_container_width=True)

# ==================================================
# PAGE 2: PERMANENT PREDICTION HISTORY
# ==================================================

elif page == "Prediction History":

    st.header("📋 Permanent Prediction History")

    history_df = load_history()

    if history_df.empty:

        st.info("No saved predictions available yet.")

    else:

        # Summary metrics
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Analyses",
            len(history_df)
        )

        col2.metric(
            "High Risk Model Outputs",
            int(
                (history_df["predicted_category"] == "High Risk").sum()
            )
        )

        col3.metric(
            "Average Model Confidence",
            f"{history_df['model_confidence'].mean():.2f}%"
        )

        st.divider()

        # Search and filter
        st.subheader("Search and Filter Records")

        search = st.text_input("Search by prediction category")

        categories = sorted(
            history_df["predicted_category"].unique()
        )

        selected_category = st.selectbox(
            "Filter by category",
            ["All"] + categories
        )

        filtered_df = history_df.copy()

        if selected_category != "All":

            filtered_df = filtered_df[
                filtered_df["predicted_category"] == selected_category
            ]

        if search:

            filtered_df = filtered_df[
                filtered_df["predicted_category"].str.contains(
                    search,
                    case=False,
                    na=False
                )
            ]

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

        # Category distribution
        st.subheader("Prediction Category Distribution")

        category_counts = (
            history_df["predicted_category"]
            .value_counts()
            .reset_index()
        )

        category_counts.columns = [
            "Category",
            "Total Predictions"
        ]

        fig = px.pie(
            category_counts,
            names="Category",
            values="Total Predictions",
            hole=0.4
        )

        st.plotly_chart(fig, use_container_width=True)

        # Download history
        st.subheader("Export Records")

        st.download_button(
            "Download Complete History CSV",
            data=filtered_df.to_csv(index=False),
            file_name="maternal_prediction_history.csv",
            mime="text/csv"
        )

        st.divider()

        # Clear database history
        st.subheader("Database Management")

        if st.button("Clear All Prediction History"):

            connection = get_connection()

            connection.execute(
                "DELETE FROM prediction_history"
            )

            connection.commit()
            connection.close()

            st.success("Prediction history cleared.")

            st.rerun()

# ---------------- DISCLAIMER ----------------

st.divider()

st.caption(
    "Educational analytics project only. Model outputs, "
    "confidence scores and statistical alerts are not clinically "
    "validated and must not be used for medical decisions."
)

st.caption(
    "Prediction records are stored locally in the SQLite database."
)
