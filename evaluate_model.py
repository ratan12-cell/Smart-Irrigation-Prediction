
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# Load Dataset
df = pd.read_csv("dataset/irrigation.csv")

X = df.drop("irrigation_needed", axis=1)
y = df["irrigation_needed"].astype(str).str.strip().str.lower()

# Features
categorical = ["Crop", "Growth_Stage"]
numerical = [
    "DAP", "Temperature", "Humidity",
    "Soil_Moisture", "Rainfall"
]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
])

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20,
    random_state=42, stratify=y
)

# Five Algorithms
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    ),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC()
}

results = []
best_accuracy = -1
best_name = ""
best_pipeline = None
best_predictions = None

# Train and Evaluate
for name, algorithm in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", algorithm)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    results.append({
        "Model": name,
        "Accuracy": accuracy * 100,
        "Precision": precision_score(
            y_test, predictions, average="weighted"
        ) * 100,
        "Recall": recall_score(
            y_test, predictions, average="weighted"
        ) * 100,
        "F1 Score": f1_score(
            y_test, predictions, average="weighted"
        ) * 100
    })

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_name = name
        best_pipeline = pipeline
        best_predictions = predictions

# Save Comparison
result_df = pd.DataFrame(results)
result_df.to_csv("models/model_comparison.csv", index=False)

print("\nMODEL PERFORMANCE")
print(result_df.round(2).to_string(index=False))

# Accuracy Graph
plt.figure(figsize=(10, 5))
sns.barplot(
    data=result_df,
    x="Model",
    y="Accuracy"
)
plt.title("ML Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("models/accuracy_comparison.png")
plt.close()

# Best Model Confusion Matrix
cm = confusion_matrix(
    y_test, best_predictions,
    labels=["no", "yes"]
)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Not Needed", "Needed"],
    yticklabels=["Not Needed", "Needed"]
)

plt.title(f"Confusion Matrix - {best_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("models/confusion_matrix.png")
plt.close()

print("\nBest Model:", best_name)
print("\nAll evaluation files saved successfully!")
