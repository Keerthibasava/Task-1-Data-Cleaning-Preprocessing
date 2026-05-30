# Task 1: Data Cleaning & Preprocessing

## Objective
The objective of this task is to clean and preprocess raw data before applying Machine Learning algorithms.

## Dataset
Titanic Dataset

## Tools Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- VS Code

## Steps Performed

### 1. Data Loading
Loaded the Titanic dataset using Pandas.

### 2. Data Exploration
- Checked dataset structure
- Viewed first few rows
- Identified missing values

### 3. Data Cleaning
- Removed unnecessary columns:
  - Name
  - Ticket
  - Cabin

### 4. Missing Value Handling
- Filled missing Age values using median.
- Filled missing Embarked values using mode.

### 5. Encoding
- Applied Label Encoding on Sex column.
- Applied One-Hot Encoding on Embarked column.

### 6. Feature Scaling
- Standardized numerical features:
  - Age
  - Fare

### 7. Outlier Detection
- Visualized outliers using Boxplot.

### 8. Outlier Removal
- Removed outliers using IQR method.

### 9. Output Generation
- Saved cleaned dataset.
- Saved boxplot image.

## Files Included

- Titanic-Dataset.csv
- task1.py
- cleaned_titanic.csv
- boxplot_before.png
- README.md

## Learning Outcomes

- Data Cleaning
- Handling Missing Values
- Encoding Techniques
- Feature Scaling
- Outlier Detection
- Outlier Removal
- Data Preprocessing for Machine Learning