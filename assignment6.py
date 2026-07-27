# ==========================================================
# AI & ML Assignment 6
# Weather Condition Classification using SVM
# ==========================================================

import pandas as pd
import numpy as np
import requests

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.svm import SVC

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

import matplotlib.pyplot as plt
import seaborn as sns
print("="*60)
print("Fetching Weather Data")
print("="*60)
url = "https://api.open-meteo.com/v1/forecast?latitude=28.6139&longitude=77.2090&hourly=temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m&forecast_days=7"

response = requests.get(url)

weather = response.json()

print("Weather data fetched successfully.")
# ==========================================================
# Convert JSON to DataFrame
# ==========================================================

df = pd.DataFrame({
    "Temperature": weather["hourly"]["temperature_2m"],
    "Humidity": weather["hourly"]["relative_humidity_2m"],
    "Pressure": weather["hourly"]["surface_pressure"],
    "WindSpeed": weather["hourly"]["wind_speed_10m"]
})

print("\nFirst Five Records")
print(df.head())
print("\nDataset Shape")
print(df.shape)
print("\nDataset Information")
print(df.info())
# ==========================================================
# Create Target Variable
# ==========================================================

# Create Target Variable

# Create Target Variable

df["Weather_Class"] = np.where(
    df["Temperature"] >= 30,
    "Warm",
    "Cool"
)
print("\nWeather Class Distribution")
print(df["Weather_Class"].value_counts())


print("\nDataset with Target Variable")
print(df.head())
print("\nInput Features")
print(df.columns[:-1])

print("\nTarget Variable")
print("Weather_Class")
# ==========================================================
# Check Missing Values
# ==========================================================

print("\nMissing Values")
print(df.isnull().sum())
print("\nNo unnecessary columns found.")
# ==========================================================
# Encode Target Variable
# ==========================================================

encoder = LabelEncoder()

df["Weather_Class"] = encoder.fit_transform(df["Weather_Class"])

print("\nEncoded Target Variable")
print(df.head())
# ==========================================================
# Separate Features and Target
# ==========================================================

X = df[["Temperature", "Humidity", "Pressure", "WindSpeed"]]

y = df["Weather_Class"]

print("\nFeature Matrix Shape:", X.shape)
print("Target Shape:", y.shape)
# ==========================================================
# Train-Test Split
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples :", X_train.shape)
print("Testing Samples  :", X_test.shape)
# ==========================================================
# Feature Scaling
# ==========================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

print("\nFeature Scaling Completed Successfully.")
print("\nClass Labels:")
print(encoder.classes_)
# ==========================================================
# Task 3 : Model Development
# ==========================================================

print("\n" + "="*60)
print("Training SVM Model")
print("="*60)

svm_model = SVC(kernel="rbf", random_state=42)

svm_model.fit(X_train, y_train)

print("Model Training Completed Successfully.")

# Prediction

y_pred = svm_model.predict(X_test)

print("\nFirst 10 Predictions")

print(y_pred[:10])
# ==========================================================
# Model Evaluation
# ==========================================================

print("\n" + "="*60)
print("Model Evaluation")
print("="*60)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nClassification Report")
print(classification_report(y_test, y_pred, target_names=encoder.classes_))
# ==========================================================
# Confusion Matrix
# ==========================================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix")
print(cm)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.savefig("images/confusion_matrix.png")

plt.show()
