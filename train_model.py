
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, classification_report

# 1. Load Dataset
df = pd.read_csv("dataset/irrigation.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# 2. Separate Features and Target
X = df.drop("irrigation_needed", axis=1)
y = df["irrigation_needed"].astype(str).str.strip().str.lower()

# 3. Identify Column Types
categorical_features = ["Crop", "Growth_Stage"]

numerical_features = [
    "DAP",
    "Temperature",
    "Humidity",
    "Soil_Moisture",
    "Rainfall"
]

# 4. Data Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ]
)

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# 6. Define Five Algorithms
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    ),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC()
}

# 7. Train and Evaluate Models
results = {}
best_accuracy = -1
best_model = None
best_model_name = ""

print("\n========== MODEL TRAINING ==========")

for name, algorithm in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    results[name] = accuracy

    print(f"\n{name}")
    print(f"Accuracy: {accuracy * 100:.2f}%")

    print(classification_report(y_test, predictions))

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = pipeline
        best_model_name = name

# 8. Save Best Model
joblib.dump(best_model, "models/best_model.pkl")

# 9. Final Results
print("\n========== FINAL MODEL COMPARISON ==========")

for name, accuracy in results.items():
    print(f"{name}: {accuracy * 100:.2f}%")

print("\nBest Model:", best_model_name)
print(f"Best Accuracy: {best_accuracy * 100:.2f}%")

print("\nBest Model Saved Successfully!")
