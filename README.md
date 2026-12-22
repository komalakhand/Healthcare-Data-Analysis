# Healthcare Data Analysis
### Maternal Healthcare Risk Factor Analysis & Insights Platform

<p align="center">
  <a href="https://healthcare-data-analysis-komal.streamlit.app/">
    <img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open in Streamlit"/>
  </a>
</p>

<p align="center">
  An interactive healthcare analytics platform combining data analysis, machine learning, risk estimation, smart alerts, and reporting in one unified application.
</p>

## 🚀 Live Demo

**[Open Healthcare Data Analysis – Live Application](https://healthcare-data-analysis-komal.streamlit.app/)**

## 📌 Project Overview

Healthcare Data Analysis is a maternal healthcare analytics platform developed using Python, Machine Learning, and Streamlit.

The application analyzes maternal health indicators, estimates risk categories using a machine learning model, highlights selected health-related conditions through informational alerts, and generates structured summaries for healthcare review.

The objective is to demonstrate how data analytics and machine learning can help organize healthcare-related information and present meaningful insights through an interactive dashboard.

## ✨ Key Features

### 1. Dashboard
- Overview of maternal health data.
- Risk category distribution.
- Interactive data visualizations.
- Key analytical indicators.

### 2. Risk Prediction
- Estimates maternal health risk categories using a Random Forest model.
- Accepts health indicator inputs.
- Displays prediction results and model score.
- Shows feature importance.

### 3. Smart Alerts
- Highlights selected health-indicator conditions.
- Displays risk-related informational alerts.
- Provides recent flagged records for review.

### 4. Prediction History
- Stores previous prediction records in SQLite.
- Supports filtering and reviewing historical predictions.
- Allows CSV export.
- Supports individual record deletion.

### 5. Patient Records
- Add and view additional records.
- Maintains records separately from the original training dataset.

### 6. Analytics & Reports
- Descriptive statistical analysis.
- Risk-wise indicator comparisons.
- Correlation heatmap.
- Feature importance visualization.
- Downloadable CSV reports.

### 7. Patient Guidance
- Displays general, non-prescriptive information based on model output.
- Includes important warning signs that require medical assessment.

### 8. Doctor Review Summary
- Generates a structured summary of entered health indicators.
- Includes model output, model score, and selected statistical flags.
- Supports CSV download for further review.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Algorithm | Random Forest Classifier |
| Visualization | Plotly |
| Web Application | Streamlit |
| Database | SQLite |
| Model Serialization | Joblib |
| Development Environment | VS Code |

## 📊 Dataset

**Maternal Health Risk Dataset – UCI Machine Learning Repository**

Dataset source:

https://archive.ics.uci.edu/dataset/863/maternal+health+risk

The dataset contains 1,013 records and the following variables:

| Feature | Description |
|---|---|
| Age | Maternal age |
| SystolicBP | Systolic blood pressure |
| DiastolicBP | Diastolic blood pressure |
| BS | Blood sugar |
| BodyTemp | Body temperature |
| HeartRate | Heart rate |
| RiskLevel | Target risk category |

The dataset was collected from healthcare facilities in Bangladesh. Its coverage is limited and results may not generalize to other populations.

## 🧠 Machine Learning Workflow

The project uses a Random Forest Classification model.

Workflow:
1. Data inspection and quality assessment.
2. Data cleaning and preprocessing.
3. Exploratory Data Analysis (EDA).
4. SQL-based data analysis.
5. Model training and evaluation.
6. Risk category estimation.
7. Feature importance analysis.
8. Integration of the trained model into the Streamlit application.

## 📁 Project Structure

```text
Healthcare-Data-Analysis/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│       └── maternal_health_cleaned.csv
│
├── models/
│   └── maternal_risk_model.joblib
│
├── notebooks/
│
├── reports/
│   ├── eda_charts/
│   └── generated/
│
├── sql/
│   └── analysis_queries.sql
│
├── src/
│   ├── data_inspection.py
│   ├── data_quality.py
│   ├── data_cleaning.py
│   ├── eda_analysis.py
│   ├── sql_analysis.py
│   ├── train_model.py
│   ├── create_history_table.py
│   ├── generate_reports.py
│   └── project_health_check.py
│
├── .streamlit/
│   └── config.toml
│
├── .gitignore
├── requirements.txt
└── README.md
```

## ⚙️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/komalakhand/Healthcare-Data-Analysis.git
```

### 2. Navigate to the project directory

```bash
cd Healthcare-Data-Analysis
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app/app.py
```

## 📸 Application Screenshots

Screenshots of the dashboard, risk prediction, smart alerts, patient records, and analytics sections can be added here.

## ⚠️ Limitations & Disclaimer

- This project is developed for educational and portfolio demonstration purposes.
- The machine learning model is not clinically validated.
- Predictions are estimates based on the available dataset and must not be treated as medical diagnoses.
- Alerts are informational and are not a substitute for clinical assessment.
- Patient guidance is general information and does not recommend medication or treatment.
- The dataset has limited geographic and population coverage.
- Urgent symptoms require prompt medical assessment regardless of model output.

## 👩‍💻 Author

**Komal Akhand**

B.Tech – Computer Science and Engineering (Data Science)

GitHub: https://github.com/komalakhand

LinkedIn: https://www.linkedin.com/in/komal-akhand-78305329a/

---

<p align="center">
  Developed with Python, Machine Learning, SQL and Streamlit.
</p>