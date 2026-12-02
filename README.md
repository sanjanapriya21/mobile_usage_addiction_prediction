# **📱 Mobile Usage Addiction Prediction**

## **📌 Project Overview**

This project focuses on predicting mobile usage addiction using Machine Learning techniques. It analyzes users' mobile usage patterns, lifestyle habits, and behavioral factors to estimate their addiction level.

The project includes a Streamlit web application for interactive predictions and monitoring features to track incoming data.

## **🎯 Objectives**

- Predict mobile usage addiction using Machine Learning.
- Analyze the impact of mobile usage on lifestyle and behavior.
- Build an interactive web application for predictions.
- Monitor incoming data for data drift.

## **🛠️ Technologies Used**

- **Python** – Programming language
- **Pandas & NumPy** – Data manipulation
- **Scikit-learn** – Machine Learning
- **Streamlit** – Web application
- **MLflow** – Experiment tracking
- **DVC** – Data and pipeline versioning
- **Evidently AI** – Data drift monitoring

## **🤖 Machine Learning Model**

- **Algorithm:** Support Vector Regression (SVR)
- Data preprocessing and feature engineering
- Model training and evaluation
- Model saved for application-based predictions

## **✨ Project Features**

- Interactive mobile addiction prediction
- Model performance monitoring
- MLflow experiment tracking
- Automatic prediction input logging
- Data drift detection using Evidently AI
- DVC pipeline management

## **📂 Project Structure**

```text
mobile_usage_addiction_prediction/
│
├── app/
│   └── app.py
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── data_drift.py
│   └── Mlflow_tracking.py
│
├── data/
├── models/
├── reports/
├── notebooks/
├── .streamlit/
│
├── dvc.yaml
├── dvc.lock
├── requirements.txt
└── README.md
```

## **⚙️ Installation and Setup**

**1. Clone the repository**

```bash
git clone https://github.com/sanjanapriya21/mobile_usage_addiction_prediction.git
```

**2. Navigate to the project folder**

```bash
cd mobile_usage_addiction_prediction
```

**3. Install the required libraries**

```bash
pip install -r requirements.txt
```

## **🚀 Run the Application**

```bash
streamlit run app/app.py
```

## **📊 Data Drift Monitoring**

Evidently AI is used to compare incoming prediction data with the reference training data.

The monitoring process includes:
- Collecting incoming prediction records
- Comparing reference and current data
- Identifying changes in data distributions
- Generating an HTML drift report

Run the monitoring script:

```bash
python src/data_drift.py
```

## **📈 Experiment Tracking**

MLflow is used to track machine learning experiments and model information.

## **📦 Data Versioning**

DVC is used to manage dataset versions and track the machine learning pipeline.

## **👩‍💻 Author**

**Sanjana Priya**
