# IT Support Ticket Priority Prediction

## Project Overview

This project uses Machine Learning to predict the priority of IT support tickets based on information available when a ticket is created.

The project includes data analysis, data preprocessing, model training, model evaluation, and a web application built using Streamlit.

## Objectives

- Analyze IT support ticket data using Pandas.
- Clean and preprocess the dataset.
- Perform Exploratory Data Analysis (EDA).
- Train and compare multiple Machine Learning models.
- Evaluate models using Accuracy and Macro F1-Score.
- Build a web application for ticket priority prediction.

## Dataset

**Dataset:** ITSM Data

**Source:** [Kaggle - ITSM Data](https://www.kaggle.com/datasets/ahanwadi/itsm-data)

## Machine Learning Models

The project compares:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Tuned Decision Tree

The original Decision Tree achieved the best test performance.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Jupyter Notebook
- Joblib

## Project Structure

```text
IT-Support-Ticket-Prediction/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   └── best_ticket_priority_model.pkl
├── notebooks/
│   └── IT_Ticket_Priority_Analysis.ipynb
├── outputs/
│   ├── charts/
│   └── reports/
└── README.md
```

## Running the Application

1. Clone the repository.
2. Install the required dependencies.
3. Run the Streamlit application.

```bash
python -m streamlit run app/streamlit_app.py
```

## Project Status

Machine Learning model training, evaluation, and Streamlit application development completed. Final validation and documentation are in progress.SS