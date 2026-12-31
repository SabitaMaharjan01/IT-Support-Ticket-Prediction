# IT Support Ticket Priority Prediction

## 1. Project Overview

### 1.1 Introduction

Information Technology (IT) support teams receive numerous service requests and incident reports from users. Each ticket needs to be assigned an appropriate priority so that support teams can determine which issues require immediate attention.

Manually assigning ticket priorities can be time-consuming and may lead to inconsistent decisions.

This project develops a Machine Learning-based system that predicts IT support ticket priority using historical ticket information.

The trained model is integrated into a Streamlit web application, allowing users to enter ticket information and receive a predicted priority.

### 1.2 Project Objectives

- Explore and analyze historical IT support ticket data.
- Clean and preprocess the dataset.
- Perform Exploratory Data Analysis (EDA).
- Select relevant features for prediction.
- Train and evaluate multiple Machine Learning algorithms.
- Perform cross-validation and hyperparameter tuning.
- Identify the best-performing model.
- Develop an interactive Streamlit application.
- Deploy the application locally using Docker.

### 1.3 Problem Statement

IT support teams need to prioritize service tickets efficiently. Manual prioritization can be inconsistent and time-consuming.

This project addresses the problem by developing a predictive system that estimates ticket priority using information available when a ticket is created.

### 1.4 Project Scope

The project supports four priority classes:

- Priority 2
- Priority 3
- Priority 4
- Priority 5

Priority 1 was excluded because the dataset contained only three records for that class, which was insufficient for reliable model training and evaluation.

The application is intended as a decision-support tool and does not replace the judgment of IT support personnel.

## 2. Dataset Collection and Description

### 2.1 Data Source

The dataset was obtained from Kaggle.

**Dataset:** ITSM Data

**Source:** https://www.kaggle.com/datasets/ahanwadi/itsm-data

The dataset contains historical IT Service Management ticket records, including priority, impact, urgency, categories, configuration items, and timestamps.

### 2.2 Dataset Overview

- Total records: 46,606
- Total columns: 25
- Data format: CSV
- Target variable: Priority

### 2.3 Target Variable

The target variable is `Priority`.

| Priority | Number of Records |
|---|---:|
| 1 | 3 |
| 2 | 697 |
| 3 | 5,323 |
| 4 | 22,717 |
| 5 | 16,486 |
| Missing | 1,380 |

Records with missing Priority values were excluded. Priority 1 was also excluded from model training.

The final model supports priority classes 2, 3, 4, and 5.

### 2.4 Selected Features

| Feature | Description |
|---|---|
| Impact | Impact of the incident |
| Urgency | Urgency of the incident |
| Category | Ticket category |
| CI_Cat | Configuration Item category |
| CI_Subcat | Configuration Item subcategory |
| Open_Year | Year ticket was opened |
| Open_Month | Month ticket was opened |
| Open_Hour | Hour ticket was opened |
| Open_Day | Day of the week ticket was opened |

### 2.5 Dataset Preparation

The dataset was inspected for missing values, data types, and duplicate records.

The `Open_Time` column was used to extract year, month, hour, and day information.

Resolution time and closure delay were excluded from model training because they become available after a ticket is created.

## 3. Data Cleaning and Preprocessing

### 3.1 Handling Missing Values

The original dataset contained 1,380 records with missing values in the target variable `Priority`.

These records were associated with tickets where Impact was recorded as `NS`.

Since supervised learning requires known target values, these records were removed from model training.

### 3.2 Handling Inconsistent Data

Inconsistent representations of categorical values, particularly in the Urgency column, were inspected and prepared for consistent processing.

Categorical and numerical features were handled separately.

### 3.3 Duplicate Record Checking

The dataset was checked for duplicate rows and duplicate Incident IDs.

No duplicate rows or duplicate Incident IDs were identified.

### 3.4 Feature Engineering

The original `Open_Time` column was used to extract:

- `Open_Year`
- `Open_Month`
- `Open_Hour`
- `Open_Day`

### 3.5 Categorical Feature Encoding

One-Hot Encoding was applied to categorical features:

- Impact
- Urgency
- Category
- CI_Cat
- CI_Subcat

The encoder used `handle_unknown='ignore'` to handle previously unseen categories.

### 3.6 Numerical Feature Scaling

StandardScaler was used to scale:

- Open_Year
- Open_Month
- Open_Hour
- Open_Day

### 3.7 Missing Value Imputation

SimpleImputer was used with the most frequent strategy for the categorical and numerical feature groups.

### 3.8 Preprocessing Pipeline

The preprocessing workflow used:

- SimpleImputer
- OneHotEncoder
- StandardScaler
- ColumnTransformer
- Scikit-learn Pipeline

The preprocessing operations were combined with the classifier to ensure consistent transformations during training and prediction.

## 4. Exploratory Data Analysis (EDA)

### 4.1 Introduction

Exploratory Data Analysis was performed using Pandas, Matplotlib, and Seaborn.

The purpose was to understand the dataset structure, identify patterns, and examine relationships between ticket attributes.

### 4.2 Priority Distribution

Priority 4 had the highest number of records, followed by Priority 5, Priority 3, and Priority 2.

This indicated that the dataset had an imbalanced target distribution.

### 4.3 Impact and Urgency Analysis

Impact and Urgency were examined because they are important factors in determining IT support ticket priority.

Their distributions and relationships with Priority were analyzed.

### 4.4 Ticket Category Analysis

The following categorical features were explored:

- Category
- CI_Cat
- CI_Subcat

This analysis helped identify frequently occurring ticket and configuration item categories.

### 4.5 Date and Time Analysis

Ticket opening timestamps were analyzed to identify patterns related to:

- Ticket creation year
- Ticket creation month
- Ticket creation hour
- Day of the week

### 4.6 Resolution Time Analysis

Resolution time and closure delay were examined to understand how long tickets took to resolve.

These variables were used for exploratory analysis only and excluded from model training to avoid data leakage.

### 4.7 EDA Summary

The exploratory analysis identified an imbalanced priority distribution, important relationships involving Impact and Urgency, and useful ticket category and time-related information.

These findings helped guide feature selection and model development.

## 5. Feature Selection and Train-Test Splitting

### 5.1 Feature Selection

Nine input features were selected:

- Impact
- Urgency
- Category
- CI_Cat
- CI_Subcat
- Open_Year
- Open_Month
- Open_Hour
- Open_Day

The target variable was `Priority`.

Resolution and closure-related features were excluded because they are unavailable when a new ticket is created.

### 5.2 Defining Input Features and Target Variable

- `X`: Contains the nine selected input features.
- `y`: Contains the ticket Priority values.

### 5.3 Train-Test Splitting

The dataset was divided using Scikit-learn's `train_test_split()`.

- Training proportion: 80%
- Testing proportion: 20%
- Random state: 42
- Stratification: Enabled

Stratification maintained approximately the same priority distribution in both subsets.

### 5.4 Dataset Split Results

| Dataset | Number of Records |
|---|---:|
| Training dataset | 36,178 |
| Testing dataset | 9,045 |
| Total | 45,223 |

The training dataset was used for model development, while the testing dataset was reserved for final evaluation.

## 6. Machine Learning Model Development

### 6.1 Introduction

Three supervised classification algorithms were trained:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

### 6.2 Logistic Regression

Logistic Regression is a classification algorithm that estimates the probability of an input belonging to different classes.

It was used to classify tickets into priority classes 2, 3, 4, and 5.

### 6.3 Decision Tree Classifier

Decision Tree is a supervised learning algorithm that makes predictions by learning decision rules from training data.

It creates a tree-like structure in which decisions are based on input features.

### 6.4 Random Forest Classifier

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve prediction performance.

The model was included to compare an ensemble-based approach against individual classification algorithms.

### 6.5 Model Training

Each algorithm was combined with the preprocessing pipeline using Scikit-learn's Pipeline.

The models were trained using the training dataset containing 36,178 records.

### 6.6 Cross-Validation

Five-fold Stratified K-Fold Cross-Validation was performed.

Configuration:

- Number of folds: 5
- Shuffle: True
- Random state: 42
- Evaluation metric: Macro F1-score

Macro F1-score gives equal importance to each class when calculating the average F1-score.

### 6.7 Hyperparameter Tuning

GridSearchCV was used to optimize the Decision Tree Classifier.

The best parameters were:

| Hyperparameter | Best Value |
|---|---:|
| max_depth | 5 |
| min_samples_leaf | 2 |
| min_samples_split | 2 |

The best cross-validation Macro F1-score was approximately 0.999227.

### 6.8 Model Selection

The original Decision Tree Classifier achieved the strongest overall testing results among the three initial models.

The original Decision Tree pipeline was selected and saved for integration into the Streamlit application.

The tuned model was evaluated separately but did not outperform the original model on the testing dataset.

## 7. Model Evaluation and Comparison

### 7.1 Evaluation Metrics

The following metrics were used:

- Accuracy
- Macro F1-score
- Cross-validation Macro F1-score

Macro F1-score was particularly useful because the dataset contained an imbalanced distribution of priority classes.

### 7.2 Model Performance Comparison

| Model | Accuracy | Macro F1-score |
|---|---:|---:|
| Logistic Regression | 99.96% | 99.94% |
| Decision Tree | 99.98% | 99.97% |
| Random Forest | 99.97% | 99.78% |
### Model Performance Visualization

The following chart compares the accuracy and Macro F1-scores
of the three classification models.

![Model Performance Comparison](../charts/model_comparison.png)

### 7.3 Cross-Validation Results

| Model | Mean CV Macro F1-score |
|---|---:|
| Logistic Regression | 0.998364 |
| Decision Tree | 0.999227 |
| Random Forest | 0.999155 |

The Decision Tree achieved the highest mean cross-validation Macro F1-score.

### 7.4 Hyperparameter Tuning Results

The tuned Decision Tree achieved:

- Accuracy: 99.97%
- Macro F1-score: 99.87%
- Best cross-validation Macro F1-score: 0.999227

The original Decision Tree performed better on the testing dataset and was selected as the final model.

### 7.5 Confusion Matrix

The Logistic Regression confusion matrix was:

| Actual / Predicted | Priority 2 | Priority 3 | Priority 4 | Priority 5 |
|---|---:|---:|---:|---:|
| Priority 2 | 139 | 0 | 0 | 0 |
| Priority 3 | 0 | 1063 | 0 | 2 |
| Priority 4 | 0 | 2 | 4542 | 0 |
| Priority 5 | 0 | 0 | 0 | 3297 |

The results show that Logistic Regression correctly classified most testing records.

### 7.6 Final Model Selection

The original Decision Tree Classifier was selected based on its testing and cross-validation performance.

Final model results:

- Testing Accuracy: 99.98%
- Testing Macro F1-score: 99.97%
- Mean Cross-Validation Macro F1-score: 0.999227

The trained model was saved using Joblib.

### 7.7 Interpretation of Results

The models achieved exceptionally high performance on the testing dataset.

One possible explanation is the strong relationship between ticket Impact, Urgency, and Priority in IT service management.

These features provide important information for determining ticket priority.

However, the results should be interpreted carefully. They demonstrate performance on this dataset and do not guarantee equivalent results on different real-world ticket data.

## 8. Streamlit Application and Docker Deployment

### 8.1 Streamlit Application

Streamlit was used to develop an interactive web application for IT support ticket priority prediction.

Users can enter ticket information and receive a predicted priority from the trained model.

### 8.2 User Input Features

The application collects:

- Impact
- Urgency
- Category
- Configuration Item Category
- Configuration Item Subcategory
- Opening Year
- Opening Month
- Opening Hour
- Opening Day

### 8.3 Model Integration

The trained Decision Tree pipeline was saved using Joblib.

Model file:

`models/best_ticket_priority_model.pkl`

The Streamlit application loads the saved model using `joblib.load()`.

When the user submits ticket information, the application:

1. Collects the entered information.
2. Converts the input into a Pandas DataFrame.
3. Passes the input to the trained model.
4. Generates a priority prediction.
5. Displays the predicted priority and description.

### 8.4 Local Application Execution

The application can be started using:

```bash
python -m streamlit run app/streamlit_app.py
```

Local application address:

`http://localhost:8501`

### 8.5 Docker Containerization

Docker was used to package the Streamlit application and trained model into a container.

The Docker configuration uses:

- Python 3.12 Slim as the base image.
- requirements.txt for dependencies.
- Application source code.
- Saved machine learning model.

The container exposes port 8501.

### 8.6 Docker Image Creation

The Docker image was built using:

```bash
docker build -t ticket-priority-prediction .
```

### 8.7 Running the Docker Container

The application was started using:

```bash
docker run -d --name ticket-priority-app -p 8501:8501 ticket-priority-prediction
```

The application is accessible locally at:

`http://localhost:8501`

### 8.8 Domain Access Configuration

The selected public subdomain is:

`https://tickets.maharjansabita.com.np`

Cloudflare Tunnel was selected to connect the domain to the locally hosted application.

The intended service configuration uses HTTP and forwards requests to:

`localhost:8501`

This approach avoids directly exposing the application port through router port forwarding.

## 9. Project Limitations

Although the project achieved strong evaluation results, several limitations should be considered.

### 9.1 Limited Priority 1 Records

The original dataset contained only three Priority 1 records. This class was excluded from model training.

Consequently, the application cannot predict Priority 1.

### 9.2 Dataset Imbalance

The dataset contains significantly different numbers of records across priority classes.

Although Macro F1-score and stratified cross-validation were used, the imbalance remains a limitation.

### 9.3 Dataset Dependency

The model was trained using historical ITSM data. Its performance may differ when applied to tickets from other organizations or IT environments.

### 9.4 High Evaluation Scores

The model achieved exceptionally high testing scores.

Impact and Urgency are closely related to ticket priority, which may explain much of the predictive performance.

Further validation on independent data from another source would help determine how well the model generalizes.

### 9.5 Decision-Support Nature

The model provides predictions and should not be treated as a replacement for professional IT support decisions.

## 10. Future Improvements

The project can be improved in several ways:

- Collect additional IT support ticket data, particularly Priority 1 examples.
- Evaluate the model using an independent external dataset.
- Explore additional classification algorithms.
- Improve the Streamlit interface and user experience.
- Display prediction confidence where appropriate.
- Add prediction history and reporting features.
- Integrate the application with an IT service management platform.
- Improve deployment monitoring and availability.
- Implement automated model retraining as new data becomes available.

## 11. Conclusion

This project successfully demonstrates the development of a Machine Learning-based IT Support Ticket Priority Prediction system.

The workflow included dataset collection, data cleaning, feature engineering, exploratory data analysis, feature selection, model training, cross-validation, hyperparameter tuning, and model evaluation.

Three classification algorithms were compared, and the original Decision Tree Classifier was selected as the final model based on its performance.

The trained model was integrated into a Streamlit web application, packaged using Docker, and prepared for access through a custom domain.

The project demonstrates how Machine Learning can be applied to IT Service Management to support more consistent and efficient ticket prioritization.

## 12. References

1. **Kaggle – ITSM Data Dataset:** https://www.kaggle.com/datasets/ahanwadi/itsm-data
2. **Pandas Documentation:** https://pandas.pydata.org/docs/
3. **Scikit-learn Documentation:** https://scikit-learn.org/stable/
4. **Matplotlib Documentation:** https://matplotlib.org/stable/
5. **Seaborn Documentation:** https://seaborn.pydata.org/
6. **Streamlit Documentation:** https://docs.streamlit.io/
7. **Docker Documentation:** https://docs.docker.com/
8. **Joblib Documentation:** https://joblib.readthedocs.io/