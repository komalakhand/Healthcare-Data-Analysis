# MaternalCare Intelligence
### Maternal Healthcare Risk Factor Analysis & Insights Platform

An interactive healthcare analytics platform designed to explore maternal health indicators, estimate risk categories using a machine learning model, generate alerts, and provide structured summaries for healthcare review.

> **Note:** This is an educational decision-support prototype, not a clinically validated medical system. Its predictions are not medical diagnoses.

## 🚀 Live Demo

**Coming soon** — deployment link will be added here.

## 📌 Project Overview

MaternalCare Intelligence combines data analytics, machine learning, interactive visualizations, and record management in one Streamlit application.

The platform uses maternal health indicators to estimate risk categories and present relevant information in an easy-to-understand dashboard.

## ✨ Key Features

- **Dashboard:** Overview of maternal health data and risk categories.
- **Risk Prediction:** Machine learning-based risk category estimation from user inputs.
- **Smart Alerts:** Highlights selected health-indicator conditions for further review.
- **Prediction History:** Stores and filters previous prediction records.
- **Patient Records:** Supports adding and viewing additional records.
- **Analytics & Reports:** Interactive charts, statistical summaries, and downloadable CSV reports.
- **Patient Guidance:** Displays general, non-prescriptive information.
- **Doctor Review Summary:** Generates a structured summary that can be reviewed by a healthcare professional.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn, Random Forest |
| Visualization | Plotly |
| Application | Streamlit |
| Database | SQLite |
| Model Storage | Joblib |

## 📊 Dataset

The project uses the **Maternal Health Risk Dataset** from the UCI Machine Learning Repository.

Dataset features include:
- Age
- Systolic Blood Pressure
- Diastolic Blood Pressure
- Blood Sugar
- Body Temperature
- Heart Rate
- Risk Level (target variable)

Dataset source: [UCI Maternal Health Risk Dataset](https://archive.ics.uci.edu/dataset/863/maternal+health+risk)

The dataset contains 1,013 records and represents a limited dataset collected from healthcare facilities in Bangladesh. Its results should not be assumed to generalize to all populations.

## 🧠 Machine Learning

A Random Forest Classification model is used to estimate maternal health risk categories based on the available indicators.

The project includes:
- Data preprocessing and cleaning
- Exploratory data analysis
- Model training and evaluation
- Prediction generation
- Feature importance visualization

The model output is an estimate based on the training dataset and is not a clinically validated prediction.

## 📁 Project Structure

```text
Healthcare_Analytics_Project/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── maternal_risk_model.joblib
│
├── notebooks/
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
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project directory

```bash
cd Healthcare_Analytics_Project
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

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

Screenshots of the dashboard, prediction page, smart alerts, and analytics will be added here.

## ⚠️ Important Limitations

- This project is developed for educational and portfolio demonstration purposes.
- The model is not clinically validated and must not be used for diagnosis or treatment decisions.
- Predictions depend on the limited dataset and selected input features.
- Alerts are informational indicators, not medical diagnoses.
- Patient guidance is general information, not a substitute for professional medical advice.
- Urgent symptoms require prompt medical assessment regardless of the model output.

## 👩‍💻 Author

**Komal Akhand**

B.Tech – Computer Science and Engineering (Data Science)

GitHub: [komalakhand](https://github.com/komalakhand)

LinkedIn: [Komal Akhand](https://www.linkedin.com/in/komal-akhand-78305329a/)

---

⭐ If you find this project interesting, feel free to explore the repository.