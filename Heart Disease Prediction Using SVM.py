# ============================================================
# HEART DISEASE PREDICTION USING SUPPORT VECTOR MACHINE (SVM)
# ============================================================

# -------------------------
# Import Libraries
# -------------------------

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# -------------------------
# Load Dataset
# -------------------------

df = pd.read_csv("heart.csv")

print("\nHEART DISEASE DATASET\n")
print(df.head())

# -------------------------
# Dataset Information
# -------------------------

print("\nDataset Information\n")
print(df.info())

print("\nMissing Values\n")
print(df.isnull().sum())

# -------------------------
# Features and Target
# -------------------------

X = df.drop("target", axis=1)
y = df["target"]

# -------------------------
# Train Test Split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------
# Feature Scaling
# -------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------
# Train SVM Model
# -------------------------

model = SVC(
    kernel="rbf",
    C=1,
    gamma="scale",
    random_state=42
)

model.fit(X_train, y_train)

# -------------------------
# Prediction
# -------------------------

y_pred = model.predict(X_test)

# -------------------------
# Model Evaluation
# -------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("----------------------------")
print("Accuracy :", round(accuracy * 100,2), "%")

print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

# -------------------------
# User Input
# -------------------------

print("\n========== PATIENT DETAILS ==========\n")

age = int(input("Age : "))
sex = int(input("Sex (1=Male, 0=Female) : "))
cp = int(input("Chest Pain Type (0-3) : "))
trestbps = float(input("Resting Blood Pressure : "))
chol = float(input("Cholesterol : "))
fbs = int(input("Fasting Blood Sugar >120 (1=Yes,0=No) : "))
restecg = int(input("Resting ECG (0-2) : "))
thalach = float(input("Maximum Heart Rate : "))
exang = int(input("Exercise Induced Angina (1=Yes,0=No) : "))
oldpeak = float(input("Oldpeak : "))
slope = int(input("Slope (0-2) : "))
ca = int(input("Number of Major Vessels (0-4) : "))
thal = int(input("Thal (0-3) : "))

patient = pd.DataFrame({

    "age":[age],
    "sex":[sex],
    "cp":[cp],
    "trestbps":[trestbps],
    "chol":[chol],
    "fbs":[fbs],
    "restecg":[restecg],
    "thalach":[thalach],
    "exang":[exang],
    "oldpeak":[oldpeak],
    "slope":[slope],
    "ca":[ca],
    "thal":[thal]

})

patient = scaler.transform(patient)

prediction = model.predict(patient)

print("\n==============================")

if prediction[0] == 1:
    print("Prediction : HEART DISEASE DETECTED")
else:
    print("Prediction : NO HEART DISEASE")

print("==============================")

# -------------------------
# Confusion Matrix
# -------------------------

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Disease","Disease"]
)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.show()

# -------------------------
# Actual vs Predicted Graph
# -------------------------

plt.figure(figsize=(8,6))

plt.scatter(
    range(len(y_test)),
    y_test,
    color="blue",
    label="Actual"
)

plt.scatter(
    range(len(y_pred)),
    y_pred,
    color="red",
    marker="x",
    label="Predicted"
)

plt.xlabel("Patients")

plt.ylabel("Class")

plt.title("Actual vs Predicted Heart Disease")

plt.legend()

plt.grid(True)

plt.show()