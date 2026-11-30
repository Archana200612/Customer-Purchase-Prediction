
import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

print("=" * 50)
print("CUSTOMER PURCHASE PREDICTION - MODEL TRAINING")
print("=" * 50)

# 1. Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)

# 2. Load dataset
df = pd.read_csv("dataset/online_shoppers_intention.csv")

print("\nDataset loaded successfully!")
print("Dataset Shape:", df.shape)

# 3. Remove duplicate records
df = df.drop_duplicates()

print("Shape after removing duplicates:", df.shape)

# 4. Separate features and target
X = df.drop("Revenue", axis=1)
y = df["Revenue"].astype(int)

# 5. Identify categorical and numerical columns
categorical_cols = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_cols = X.select_dtypes(
    include=["number", "bool"]
).columns.tolist()

print("\nNumerical Columns:", len(numerical_cols))
print("Categorical Columns:", len(categorical_cols))

# 6. Numerical preprocessing
numeric_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 7. Categorical preprocessing
categorical_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 8. Combine preprocessing
preprocessor = ColumnTransformer([
    ("numeric", numeric_preprocessor, numerical_cols),
    ("categorical", categorical_preprocessor, categorical_cols)
])

# 9. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# 10. Define machine learning models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )
}

results = []

best_model = None
best_score = -1
best_model_name = ""

# 11. Train and evaluate models
for name, model in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test, probabilities
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc
    })

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC AUC:", round(roc_auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Select best model using F1 Score
    if f1 > best_score:
        best_score = f1
        best_model = pipeline
        best_model_name = name

# 12. Save model comparison results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)

# 13. Save best model
joblib.dump(
    best_model,
    "models/best_model.pkl"
)

# 14. Save best model information
with open("models/best_model_info.json", "w") as file:
    json.dump({
        "best_model": best_model_name,
        "f1_score": best_score
    }, file, indent=4)

# 15. Final output
print("\n" + "=" * 50)
print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
print("=" * 50)

print("Best Model:", best_model_name)
print("Best F1 Score:", round(best_score, 4))

print("\nSaved Files:")
print("1. models/best_model.pkl")
print("2. models/model_comparison.csv")
print("3. models/best_model_info.json")

print("\nALL MODELS TRAINED AND EVALUATED SUCCESSFULLY!")
