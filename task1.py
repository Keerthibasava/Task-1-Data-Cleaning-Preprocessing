import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

# =========================
# Load Dataset
# =========================

df = pd.read_csv("Titanic-Dataset.csv")

print("Dataset Loaded Successfully\n")

# =========================
# Basic Information
# =========================

print("First 5 Rows:\n")
print(df.head())

print("\nDataset Information:\n")
print(df.info())

print("\nMissing Values Before Cleaning:\n")
print(df.isnull().sum())

# =========================
# Drop Unnecessary Columns
# =========================

df.drop(['Name', 'Ticket', 'Cabin'], axis=1, inplace=True)

print("\nDropped Name, Ticket and Cabin columns")

# =========================
# Handle Missing Values
# =========================

df['Age'] = df['Age'].fillna(df['Age'].median())

df['Embarked'] = df['Embarked'].fillna(
    df['Embarked'].mode()[0]
)

print("Missing Values Handled")

# =========================
# Encode Categorical Variables
# =========================

encoder = LabelEncoder()

df['Sex'] = encoder.fit_transform(df['Sex'])

print("Sex Column Encoded")

# =========================
# One Hot Encoding
# =========================

df = pd.get_dummies(
    df,
    columns=['Embarked']
)

print("Embarked Column Encoded")

# =========================
# Feature Scaling
# =========================

scaler = StandardScaler()

df[['Age', 'Fare']] = scaler.fit_transform(
    df[['Age', 'Fare']]
)

print("Feature Scaling Completed")

# =========================
# Outlier Detection
# =========================

plt.figure(figsize=(8, 5))

sns.boxplot(x=df['Fare'])

plt.title("Fare Outliers Before Removal")

plt.savefig("boxplot_before.png")

plt.close()

print("Boxplot Saved")

# =========================
# Remove Outliers Using IQR
# =========================

Q1 = df['Fare'].quantile(0.25)

Q3 = df['Fare'].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - (1.5 * IQR)

upper = Q3 + (1.5 * IQR)

df = df[
    (df['Fare'] >= lower)
    &
    (df['Fare'] <= upper)
]

print("Outliers Removed")

# =========================
# Save Clean Dataset
# =========================

df.to_csv(
    "cleaned_titanic.csv",
    index=False
)

print("\nCleaned Dataset Saved")

# =========================
# Final Check
# =========================

print("\nMissing Values After Cleaning:\n")
print(df.isnull().sum())

print("\nTask Completed Successfully")