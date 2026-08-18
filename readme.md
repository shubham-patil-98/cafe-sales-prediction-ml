# Café Sales Prediction

A machine learning project that analyzes and predicts whether a café transaction is a **high-value transaction** based on transaction information.

## Project Overview

This project uses a dirty café sales dataset and follows an end-to-end machine learning workflow:

* Data cleaning
* Missing-value handling
* Exploratory Data Analysis (EDA)
* Feature engineering
* Data preprocessing
* Classification
* Model evaluation
* Hyperparameter tuning with `GridSearchCV`
* Cross-validation

A transaction is classified as **High Value** when:

```python
Total Spent >= 10
```

Otherwise, it is classified as a normal-value transaction.

## Dataset

The dataset contains café transaction information such as:

* Transaction ID
* Item
* Quantity
* Price Per Unit
* Total Spent
* Payment Method
* Location
* Transaction Date

The original dataset contains dirty and missing values, which are cleaned before modeling.

## Data Cleaning

The project handles:

* Missing values
* Invalid numeric values
* Invalid categorical values such as `ERROR`, `UNKNOWN`, and `NaN`
* Duplicate records
* Invalid transaction dates
* Missing prices using known item prices

Example:

```python
df["Quantity"] = pd.to_numeric(
    df["Quantity"],
    errors="coerce"
)
```

Known item prices are also used to recover missing `Price Per Unit` values.

## Exploratory Data Analysis

The project performs analysis such as:

* Total quantity sold by item
* Revenue by item
* Number of transactions by payment method
* Number of transactions by location
* Average spending by payment method
* Monthly transaction analysis

Examples:

```python
df.groupby("Item")["Quantity"].sum()
```

```python
df.groupby("Item")["Total Spent"].sum()
```

```python
df.groupby("Payment Method")["Transaction ID"].count()
```

## Feature Engineering

A binary target variable called `High Value` is created:

```python
df_model["High Value"] = (
    df_model["Total Spent"] >= 10
).astype("int")
```

### Target

* `0` → Normal-value transaction
* `1` → High-value transaction

### Features

The classification model uses:

* Item
* Payment Method
* Location

## Preprocessing

Categorical features are converted into numerical features using `OneHotEncoder`.

```python
OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)
```

The preprocessing is placed inside a `Pipeline` and `ColumnTransformer` so that the same transformations are applied consistently during training and prediction.

## Machine Learning Models

The project evaluates four classification algorithms:

### 1. Logistic Regression

```python
LogisticRegression()
```

### 2. K-Nearest Neighbors

```python
KNeighborsClassifier()
```

### 3. Random Forest

```python
RandomForestClassifier()
```

### 4. Decision Tree

```python
DecisionTreeClassifier()
```

## Hyperparameter Tuning

`GridSearchCV` is used to search for better model parameters.

Example:

```python
logistic_params = {
    "logistic__C": [0.01, 0.1, 1, 10, 100]
}
```

For Random Forest, parameters such as:

* Number of estimators
* Maximum depth
* Minimum samples split
* Minimum samples leaf
* Maximum leaf nodes

are tested.

Cross-validation is performed during GridSearch:

```python
GridSearchCV(
    model,
    param_grid=params,
    cv=5
)
```

## Model Evaluation

The models are evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score

### Accuracy

Measures the overall percentage of correct predictions.

### Precision

Measures how many transactions predicted as high-value were actually high-value.

### Recall

Measures how many actual high-value transactions the model successfully identified.

### F1 Score

Combines Precision and Recall into a single metric.

## Example Results

Results may vary depending on the train/test split and preprocessing.

| Model               | Accuracy | Precision | Recall |     F1 |
| ------------------- | -------: | --------: | -----: | -----: |
| Logistic Regression |   ~0.733 |    ~0.660 | ~0.583 | ~0.619 |
| KNN                 |   ~0.688 |    ~0.571 | ~0.645 | ~0.606 |
| Random Forest       |   ~0.733 |    ~0.660 | ~0.583 | ~0.619 |
| Decision Tree       |   ~0.733 |    ~0.660 | ~0.583 | ~0.619 |

These values are included as an example from the current experiment and can change after further tuning.

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

## Project Structure

```text
Cafe-Sales-Prediction/
│
├── dirty_cafe_sales.csv
├── cafe.py
└── README.md
```

## How to Run

Clone the repository and navigate into the project:

```bash
git clone <your-repository-url>
cd Cafe-Sales-Prediction
```

Create and activate a virtual environment:

```bash
python3 -m venv env
source env/bin/activate
```

Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

Run the project:

```bash
python cafe.py
```

## Machine Learning Workflow

```text
Raw Dataset
     ↓
Data Cleaning
     ↓
Missing Value Handling
     ↓
EDA
     ↓
Feature Engineering
     ↓
Train/Test Split
     ↓
ColumnTransformer
     ↓
One-Hot Encoding
     ↓
Pipeline
     ↓
Classification Models
     ↓
GridSearchCV
     ↓
Cross-Validation
     ↓
Final Evaluation
```

## Key Learning Outcomes

Through this project, I practiced:

* Cleaning real-world-style dirty data
* Handling missing values
* Working with categorical and numerical data
* GroupBy analysis
* Feature engineering
* Classification problems
* One-hot encoding
* Pipelines
* ColumnTransformer
* Train/test splitting
* Cross-validation
* Hyperparameter tuning
* Model evaluation using classification metrics

## Future Improvements

Possible improvements include:

* Adding more meaningful predictive features
* Using transaction date features
* Handling class imbalance
* Testing additional classification algorithms
* Using confusion matrices and ROC-AUC
* Improving feature engineering
* Comparing tuned and untuned models
* Creating a simple prediction interface

## Disclaimer

This project is created for **machine learning practice and learning purposes**. The `High Value` target is artificially defined using a `Total Spent` threshold of 10, so the project demonstrates the ML workflow rather than representing a production café prediction system.
