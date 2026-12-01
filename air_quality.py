# ==================================================
# PART 1: DATASET LOADING AND CLEANING
# ==================================================
import warnings
warnings.filterwarnings('ignore')

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import r2_score

os.makedirs("output_graphs", exist_ok=True)

df = pd.read_csv("chennai_air_quality.csv")

df.columns = df.columns.str.strip()
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
df = df.drop_duplicates()

for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].median())

df["AQI_Bucket"] = df["AQI_Bucket"].astype(str).str.strip()

print("Dataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

df.to_csv("chennai_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully.")



# ==================================================
# PART 2: AQI STATUS DISTRIBUTION
# ==================================================

status = df["AQI_Bucket"].value_counts()

print("\nAQI Status Distribution:")
print(status)

plt.figure(figsize=(8, 5))
status.plot(kind="bar")

plt.title("AQI Status Distribution")
plt.xlabel("AQI Status")
plt.ylabel("Number of Records")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig(
    "output_graphs/AQI_Status_Distribution.png",
    dpi=300
)
plt.show()



# ==================================================
# PART 3: TRAINING AND TESTING
# ==================================================

features = [
    "PM2.5", "PM10", "NO", "NO2", "NOx",
    "NH3", "CO", "SO2", "O3",
    "Benzene", "Toluene", "Xylene"
]

features = [col for col in features if col in df.columns]

data = df.dropna(subset=["AQI_Bucket"])

X = data[features]
y = data["AQI_Bucket"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)
print("Training: 70%")
print("Testing: 30%")


# ==================================================
# PART 4: AI MODELS AND ACCURACY.
# ==================================================

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

lr = LogisticRegression(
    max_iter=1000,
    random_state=42
)

nn = MLPClassifier(
    hidden_layer_sizes=(100,),
    max_iter=500,
    random_state=42
)

rf.fit(X_train, y_train)

imputer = SimpleImputer(strategy='median', keep_empty_features=True)

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr.fit(X_train_scaled, y_train)
nn.fit(X_train_scaled, y_train)

rf_pred = rf.predict(X_test)
lr_pred = lr.predict(X_test_scaled)
nn_pred = nn.predict(X_test_scaled)

rf_acc = accuracy_score(y_test, rf_pred)
lr_acc = accuracy_score(y_test, lr_pred)
nn_acc = accuracy_score(y_test, nn_pred)

print("\nMODEL ACCURACY")
print("Random Forest:", round(rf_acc * 100, 2), "%")
print("Logistic Regression:", round(lr_acc * 100, 2), "%")
print("Neural Network:", round(nn_acc * 100, 2), "%")

models = [
    "Random Forest",
    "Logistic Regression",
    "Neural Network"
]

accuracies = [
    rf_acc * 100,
    lr_acc * 100,
    nn_acc * 100
]

plt.figure(figsize=(8, 5))
plt.bar(models, accuracies)

plt.title("AI Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

plt.tight_layout()
plt.savefig(
    "output_graphs/Model_Accuracy_Comparison.png",
    dpi=300
)
plt.show() 


# ==================================================
# PART 5: MODEL EVALUATION
# ==================================================

cm = confusion_matrix(y_test, rf_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=rf.classes_
)

disp.plot()
plt.title("Random Forest Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "output_graphs/Confusion_Matrix_Random_Forest.png",
    dpi=300
)
plt.show()

importance = pd.DataFrame({
    "Feature": features,
    "Importance": rf.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

print("\nImportant Features:")
print(importance)

plt.figure(figsize=(9, 6))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.title("Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")

plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    "output_graphs/Feature_Importance.png",
    dpi=300
)
plt.show()


# ==================================================
# PART 6: AQI PREDICTION AND FINAL RESULTS
# ==================================================

X = df[features].fillna(df[features].median())
y = df["AQI"].dropna()
X = X.loc[y.index]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42
)

aqi_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

aqi_model.fit(X_train, y_train)

predicted_aqi = aqi_model.predict(X_test)

r2 = r2_score(y_test, predicted_aqi)

print("\nAQI PREDICTION")
print("R² Score:", round(r2, 4))

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    predicted_aqi,
    alpha=0.6
)

minimum = min(y_test.min(), predicted_aqi.min())
maximum = max(y_test.max(), predicted_aqi.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title("Actual AQI vs Predicted AQI")
plt.xlabel("Actual AQI")
plt.ylabel("Predicted AQI")

plt.tight_layout()

plt.savefig(
    "output_graphs/Actual_vs_Predicted_AQI.png",
    dpi=300
)

plt.show()

results = pd.DataFrame({
    "Actual_AQI": y_test.values,
    "Predicted_AQI": predicted_aqi
})

results.to_csv(
    "AQI_Prediction_Results.csv",
    index=False
)

print("\nFinal Observation")
print("-----------------")
print("Chennai air quality data was cleaned successfully.")
print("70% data was used for training and 30% for testing.")
print("Three classification models were compared.")
print("AQI values were predicted using Random Forest.")
print("Actual and predicted AQI values were compared.")
print("R² Score:", round(r2, 4))
