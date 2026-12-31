# IT Support Ticket Priority Prediction

## Project Overview

This project uses Machine Learning to predict the priority of IT support tickets based on information available when a ticket is created.

The project covers the complete Machine Learning workflow, including data collection, data cleaning, exploratory data analysis (EDA), feature selection, model training, model evaluation, and deployment through a Streamlit web application.

The trained model predicts ticket priorities from **P2 to P5**.

## Objectives

- Analyze IT support ticket data using Pandas and NumPy.
- Clean and preprocess the dataset.
- Perform Exploratory Data Analysis (EDA).
- Select relevant features for prediction.
- Train and compare multiple Machine Learning models.
- Evaluate models using Accuracy and Macro F1-Score.
- Build an interactive web application using Streamlit.
- Containerize the application using Docker.

## Dataset

**Dataset:** ITSM Data

**Source:** [Kaggle - ITSM Data](https://www.kaggle.com/datasets/ahanwadi/itsm-data)

The original dataset contains 46,606 records and 25 columns.

Priority 1 (P1) was excluded from model training because the dataset contained only three P1 records. Records with missing priority values were also excluded.

Therefore, the final model supports four priority classes: P2, P3, P4, and P5.

## Machine Learning Models

The project compares the following classification algorithms:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Tuned Decision Tree (using GridSearchCV)

The models were evaluated using a train-test split and 5-fold stratified cross-validation.

### Model Performance

| Model | Test Accuracy | Test Macro F1-Score |
|---|---:|---:|
| Logistic Regression | 99.96% | 99.94% |
| Decision Tree | 99.98% | 99.97% |
| Random Forest | 99.97% | 99.78% |
| Tuned Decision Tree | 99.97% | 99.87% |

The original Decision Tree was selected as the final model based on its test Macro F1-Score.

**Note:** The evaluation scores are unusually high. Further validation using an independent dataset is recommended to assess how well the model generalizes to new ticket data.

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
- Docker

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
│       ├── Project_Documentation.md
│       ├── Project_Documentation.pdf
│       └── model_comparison.csv
├── .gitignore
├── Dockerfile
├── README.md
└── requirements.txt
```

## Running the Application Locally

### 1. Clone the repository

```bash
git clone <YOUR-GITHUB-REPOSITORY-URL>
```

### 2. Navigate to the project directory

```bash
cd IT-Support-Ticket-Prediction
```

### 3. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
python -m streamlit run app/streamlit_app.py
```

The application will be available at:

```text
http://localhost:8501
```

## Running with Docker

### 1. Build the Docker image

```bash
docker build -t ticket-priority-prediction .
```

### 2. Run the container

```bash
docker run -d --name ticket-priority-app -p 8501:8501 ticket-priority-prediction
```

### 3. Access the application

Open the following URL in your browser:

```text
http://localhost:8501
```

## Limitations

- Priority 1 was excluded because of insufficient training records.
- The model supports only the four priority classes P2–P5.
- Model performance should be validated using independent, real-world ticket data.
- Predictions depend on the quality and availability of the input information.

## Future Improvements

- Test the model with additional IT support ticket datasets.
- Improve model generalization through external validation.
- Explore additional features and classification algorithms.
- Improve the user interface and prediction explanations.
- Integrate the application with an actual IT service management system.

## Project Documentation

Detailed project methodology, data analysis, model evaluation, visualizations, and findings are available in:

- [Project Documentation (PDF)](outputs/reports/Project_Documentation.pdf)
- [Project Documentation (Markdown)](outputs/reports/Project_Documentation.md)

## Project Status

**Completed:** Data preprocessing, exploratory data analysis, model training, model evaluation, Streamlit application development, Docker deployment, and project documentation.

## Author

Sabita Maharjan ☺️

