# 📊 Predictive Customer Churn Analytics for Telecom

🚀 This repository contains a comprehensive analysis and predictive modeling project aimed at identifying customers likely to churn from a fictional telecom company (Telco). The goal is to build and evaluate machine learning models that can predict churn, enabling proactive retention strategies.

---

## 📖 Table of Contents

* [Introduction](#-introduction)
* [Problem Statement](#-problem-statement)
* [Dataset](#-dataset)
* [Methodology](#-methodology)
* [Exploratory Data Analysis (EDA)](#-exploratory-data-analysis-eda)
* [Data Preprocessing](#-data-preprocessing)
* [Modeling](#-modeling)
* [Evaluation](#-evaluation)
* [Results &amp; Discussion](#-results--discussion)
* [How to Run](#-how-to-run)
* [Conclusion](#-conclusion)

---

## 🎯 Introduction

Customer churn, the phenomenon where customers stop doing business with a company, is a critical concern for subscription-based businesses like telecom providers. Acquiring new customers is often significantly more expensive than retaining existing ones. Therefore, predicting which customers are at high risk of churning allows companies to intervene proactively with targeted retention offers, promotions, or improved service.

---

## ❓ Problem Statement

The objective of this project is to develop a machine learning model that accurately predicts customer churn based on their demographic information, account details, and services used. The primary focus is on maximizing the **Recall** for the churn class (identifying as many actual churners as possible), even if it comes at the cost of some precision.

---

## 💾 Dataset

This project utilizes the **Telco Customer Churn** dataset, publicly available and commonly used for classification tasks.

* **Source:** Originally from an IBM sample dataset collection, often found on platforms like Kaggle.
  * [Kaggle Dataset Link](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
* **Content:** The dataset includes information about:
  * **Customer Demographics:** Gender, Senior Citizen status, Partner, Dependents.
  * **Account Information:** Tenure (months with the company), Contract type, Payment Method, Paperless Billing, Monthly Charges, Total Charges.
  * **Services Used:** Phone Service, Multiple Lines, Internet Service (DSL, Fiber Optic, No), Online Security, Online Backup, Device Protection, Tech Support, Streaming TV, Streaming Movies.
  * **Target Variable:** `Churn` (Yes/No indicating whether the customer left within the last month).

---

## 🛠️ Methodology

The project follows these key steps:

1. **Data Loading & Initial Exploration:** Loading the dataset using Pandas and performing a preliminary check for data types and missing values.
2. **Data Cleaning:** Handling inconsistencies (e.g., converting `TotalCharges` to numeric, handling potential missing values).
3. **Exploratory Data Analysis (EDA):** Analyzing feature distributions, correlations, and specifically visualizing the class imbalance in the target variable (`Churn`).
4. **Data Preprocessing:**
   * Separating features (X) and target (y).
   * Splitting data into training and testing sets (stratified).
   * Identifying numerical and categorical features.
   * Applying **Standard Scaling** to numerical features.
   * Applying **One-Hot Encoding** to categorical features using `ColumnTransformer` and `Pipeline` for robustness.
5. **Handling Class Imbalance:** Implementing the **SMOTE** (Synthetic Minority Over-sampling Technique) algorithm *within* the training pipeline to avoid data leakage.
6. **Model Training:** Training several classification algorithms:
   * Logistic Regression
   * Random Forest Classifier
   * XGBoost Classifier
7. **Model Evaluation:** Assessing model performance using relevant metrics like Precision, Recall, F1-Score, and AUC-ROC, focusing on the churn class. Visualizing results with Confusion Matrices.
8. **Results Comparison:** Comparing the performance of different models based on the evaluation metrics.

---

## 🔍 Exploratory Data Analysis (EDA)

A key finding during EDA was the significant **class imbalance** in the target variable `Churn`. Approximately 73.5% of customers did *not* churn, while only 26.5% did.

![Churn Distribution](churn_distribution.png)
*Figure 1: Distribution of the target variable 'Churn'. The dataset is imbalanced.*

This imbalance necessitates techniques like SMOTE during modeling to prevent the model from simply predicting the majority class (No Churn) most of the time.

*(You can add more EDA findings and visualizations here if you performed them, e.g., correlations, feature distributions vs. churn)*

---

## ✨ Data Preprocessing

Preprocessing was performed using `scikit-learn`'s `Pipeline` and `ColumnTransformer` to ensure consistency and prevent data leakage between training and testing sets.

* **Numerical Features (`tenure`, `MonthlyCharges`, `TotalCharges`):** Imputed missing `TotalCharges` (originally read as object due to empty strings for new customers) with the median, then scaled using `StandardScaler`.
* **Categorical Features:** Transformed using `OneHotEncoder` with `handle_unknown='ignore'` to manage potential new categories in future data.
* **Target Variable:** Encoded 'No' as 0 and 'Yes' as 1.
* **Train/Test Split:** Data was split 80/20, stratified by the `Churn` variable to maintain the original class distribution in both sets.
* **Imbalance Handling:** **SMOTE** was applied *only to the training data* within each model's pipeline (`imblearn.pipeline.Pipeline`). This generates synthetic samples for the minority class (Churn=1) to help the model learn its patterns better.

---

## 🤖 Modeling

Three different classification models were trained and evaluated:

1. **Logistic Regression:** A linear model often used as a baseline. Regularized using `solver='liblinear'`.
2. **Random Forest Classifier:** An ensemble method based on decision trees, known for its robustness.
3. **XGBoost Classifier:** A gradient boosting algorithm known for high performance on structured data. `use_label_encoder=False` and `eval_metric='logloss'` were set.

All models were integrated into pipelines that included the preprocessing steps and SMOTE.

---

## 📈 Evaluation

Model performance was evaluated using standard classification metrics, with a particular emphasis on the metrics for the positive class (Churn = 1).

**Key Metrics:**

* **Precision:** Measures the accuracy of positive predictions. Answers: "Of all customers predicted to churn, how many actually churned?"
  $\qquad \boxed{\text{Precision} = \frac{TP}{TP + FP}}$
* **Recall (Sensitivity):** Measures how many actual positive cases were correctly identified. Answers: "Of all customers who actually churned, how many did the model correctly identify?"
  $\qquad \boxed{\text{Recall} = \frac{TP}{TP + FN}}$
* **F1-Score:** The harmonic mean of Precision and Recall, providing a balance between the two.
  $\qquad \boxed{F_1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2TP}{2TP + FP + FN}}$
* **AUC-ROC:** Area Under the Receiver Operating Characteristic Curve. Measures the model's ability to distinguish between classes across all possible thresholds. An AUC of 1.0 is perfect, 0.5 is random guessing.

Where:

* $ TP $: True Positives (Churn correctly predicted as Churn)
* $ FP $: False Positives (No Churn incorrectly predicted as Churn)
* $ TN $: True Negatives (No Churn correctly predicted as No Churn)
* $ FN $: False Negatives (Churn incorrectly predicted as No Churn)

**Confusion Matrices:** Visual representations of the model's predictions versus the actual outcomes.

![Confusion Matrix - Logistic Regression](confusion_matrix_Regresión_Logística.png)
*Figure 2: Confusion Matrix for Logistic Regression.*

![Confusion Matrix - Random Forest](confusion_matrix_Random_Forest.png)
*Figure 3: Confusion Matrix for Random Forest.*

![Confusion Matrix - XGBoost](confusion_matrix_XGBoost.png)
*Figure 4: Confusion Matrix for XGBoost.*

---

## 📊 Results & Discussion

| Model                         | AUC-ROC         | Recall (Churn=1) | Precision (Churn=1) | F1-Score (Churn=1) | Accuracy |
| :---------------------------- | :-------------- | :--------------- | :------------------ | :----------------- | :------- |
| **Logistic Regression** | **0.840** | **0.797**  | 0.503               | 0.617              | 0.735    |
| XGBoost                       | 0.821           | 0.615            | 0.579               | 0.597              | 0.778    |
| Random Forest                 | 0.816           | 0.570            | 0.587               | 0.578              | 0.775    |

**Key Observations:**

* **Logistic Regression** achieved the **highest Recall (0.797)** for the churn class, successfully identifying nearly 80% of actual churners. This aligns well with the primary business goal of minimizing missed churners. It also had the best overall AUC-ROC.
* The trade-off for Logistic Regression's high Recall was **lower Precision (0.503)**. This means about half of the customers it flagged as likely churners were actually false positives. In a business context, this implies that retention efforts might target some customers who weren't planning to leave.
* **XGBoost** and **Random Forest** provided better overall **Accuracy** and slightly better **Precision** for the churn class, but at the cost of significantly lower Recall compared to Logistic Regression. They missed identifying a larger portion of the actual churners.
* The use of **SMOTE** was crucial in boosting the Recall, particularly for the Logistic Regression model.

**Conclusion:** Based on the goal of maximizing the identification of actual churners (high Recall), **Logistic Regression is the preferred model** in this scenario, despite its lower precision. The business would need to weigh the cost of potentially unnecessary retention efforts (due to false positives) against the cost of losing customers (due to false negatives).

---

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com/fpereira22/Predictive-Churn-Analytics-Telco.git
   cd Predictive-Churn-Analytics-Telco
   ```
2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```
3. **Install dependencies:**
   ```bash
   pip install pandas scikit-learn xgboost matplotlib seaborn imbalanced-learn
   ```
4. **Download the dataset:**
   * Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from the [Kaggle link](#-dataset).
   * Place the CSV file in the root directory of the project.
5. **Run the script:**
   ```bash
   python main.py  # Replace 'your_script_name.py' with the actual filename (e.g., main.py)
   ```
6. **Outputs:** The script will print the evaluation results to the console and save the churn distribution plot and confusion matrices as PNG files in the project directory.

---

## ✅ Conclusion

This project successfully developed and evaluated machine learning models for predicting customer churn in a telecom dataset. By leveraging preprocessing pipelines, handling class imbalance with SMOTE, and focusing on the Recall metric, the Logistic Regression model emerged as the most effective for the business objective of identifying potential churners. The results highlight the important trade-off between Precision and Recall in imbalanced classification problems.

**Future Work:**

* Explore more advanced feature engineering techniques.
* Experiment with other algorithms (e.g., LightGBM, CatBoost, Neural Networks).
* Perform hyperparameter tuning (e.g., using GridSearchCV or RandomizedSearchCV) to potentially improve model performance.
* Deploy the best model as an API for real-time predictions.
* Analyze feature importance to understand the key drivers of churn.

---
