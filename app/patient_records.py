
import streamlit as st
import pandas as pd
import sqlite3
from pathlib import Path
from datetime import datetime

st.set_page_config(
    page_title="Patient Records",
    page_icon="📋",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "maternal_health.db"

st.title("📋 Maternal Health Records Management")

st.write(
    "Manage educational dataset records and explore saved entries."
)

# ---------------- DATABASE ----------------

def get_connection():
    return sqlite3.connect(DB_PATH)

def load_records():

    connection = get_connection()

    records = pd.read_sql_query(
        "SELECT * FROM maternal_health",
        connection
    )

    connection.close()

    return records

# ---------------- RECORD OVERVIEW ----------------

st.header("1. Dataset Records")

try:
    records = load_records()

except Exception as error:
    st.error(f"Unable to load records: {error}")
    st.stop()

st.metric("Total Dataset Records", len(records))

st.dataframe(
    records,
    use_container_width=True,
    hide_index=True
)

st.divider()

# ---------------- ADD NEW RECORD ----------------

st.header("2. Add New Record")

st.info(
    "New entries are stored separately in the database. "
    "They are not automatically added to the original training dataset."
)

with st.form("new_record_form"):

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=10.0,
            max_value=70.0,
            value=25.0
        )

        systolicbp = st.number_input(
            "Systolic BP",
            min_value=50.0,
            max_value=250.0,
            value=120.0
        )

        diastolicbp = st.number_input(
            "Diastolic BP",
            min_value=30.0,
            max_value=150.0,
            value=80.0
        )

    with col2:

        bs = st.number_input(
            "Blood Sugar (dataset scale)",
            min_value=1.0,
            max_value=30.0,
            value=6.0
        )

        bodytemp = st.number_input(
            "Body Temperature (dataset scale)",
            min_value=90.0,
            max_value=110.0,
            value=98.6
        )

        heartrate = st.number_input(
            "Heart Rate",
            min_value=30.0,
            max_value=220.0,
            value=76.0
        )

    risklevel = st.selectbox(
        "Risk Category (manually entered)",
        ["Low Risk", "Mid Risk", "High Risk"]
    )

    submitted = st.form_submit_button("Save Record")

    if submitted:

        connection = get_connection()

        connection.execute("""
            CREATE TABLE IF NOT EXISTS additional_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT,
                age REAL,
                systolicbp REAL,
                diastolicbp REAL,
                bs REAL,
                bodytemp REAL,
                heartrate REAL,
                risklevel TEXT
            )
        """)

        connection.execute("""
            INSERT INTO additional_records (
                created_at, age, systolicbp,
                diastolicbp, bs, bodytemp,
                heartrate, risklevel
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            age,
            systolicbp,
            diastolicbp,
            bs,
            bodytemp,
            heartrate,
            risklevel
        ))

        connection.commit()
        connection.close()

        st.success("New record saved successfully!")
        st.rerun()

# ---------------- ADDITIONAL RECORDS ----------------

st.divider()

st.header("3. Newly Added Records")

connection = get_connection()

try:

    additional = pd.read_sql_query(
        "SELECT * FROM additional_records ORDER BY id DESC",
        connection
    )

except Exception:
    additional = pd.DataFrame()

connection.close()

if additional.empty:

    st.info("No additional records added yet.")

else:

    st.dataframe(
        additional,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Additional Records",
        additional.to_csv(index=False),
        file_name="additional_maternal_records.csv",
        mime="text/csv"
    )

st.divider()

st.caption(
    "Educational data management only. Manually entered risk categories "
    "are not medical assessments or validated diagnoses."
)
