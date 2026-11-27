import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt


data = pd.read_csv("model_comparison_students.csv")

print("Loaded dataset shape:", data.shape)

print("\nFirst five students:")
print(data.head())

print("\nDataset information:")
data.info()

print("\nMissing values:")
print(data.isna().sum())

print("\nDuplicate rows:", data.duplicated().sum())

print("\nResult distribution:")
print(data["Result"].value_counts())

features = [
    "Study_Hours",
    "Attendance_Percentage",
    "Assignment_Score",
    "Previous_Exam_Score"
]

target = "Result"

X = data[features]
y = data[target].map({"Fail": 0, "Pass": 1})

print("\nFeatures:", features)
print("Target:", target)
print("X shape:", X.shape)
print("y shape:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("\nClass distribution:")
print(pd.DataFrame({
    "Train": y_train.value_counts().sort_index(),
    "Test": y_test.value_counts().sort_index()
}))


logistic_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

tree_model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

knn_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", KNeighborsClassifier(
        n_neighbors=7,
        metric="euclidean"
    ))
])

logistic_model.fit(X_train, y_train)
tree_model.fit(X_train, y_train)
knn_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_test)
tree_predictions = tree_model.predict(X_test)
knn_predictions = knn_model.predict(X_test)

print("\nAll models trained successfully")

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

models = {
    "Logistic Regression": logistic_predictions,
    "Decision Tree": tree_predictions,
    "KNN": knn_predictions
}

comparison_results = []

for model_name, predictions in models.items():
    comparison_results.append({
        "Model": model_name,
        "Accuracy (%)": round(
            accuracy_score(y_test, predictions) * 100, 2
        ),
        "Precision": round(
            precision_score(y_test, predictions, zero_division=0), 3
        ),
        "Recall": round(
            recall_score(y_test, predictions, zero_division=0), 3
        ),
        "F1-score": round(
            f1_score(y_test, predictions, zero_division=0), 3
        )
    })

comparison_table = pd.DataFrame(comparison_results)

print("\nModel comparison:")
print(comparison_table.to_string(index=False))

print("\nConfusion matrices:")

for model_name, predictions in models.items():
    print(f"\n{model_name}:")
    print(confusion_matrix(y_test, predictions))


model_objects = {
    "Logistic Regression": logistic_model,
    "Decision Tree": tree_model,
    "KNN": knn_model
}

cv_results = []

for model_name, model in model_objects.items():
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="accuracy"
    )

    cv_results.append({
        "Model": model_name,
        "Mean CV Accuracy (%)": round(scores.mean() * 100, 2)
    })

cv_table = pd.DataFrame(cv_results)

print("\nCross-validation comparison:")
print(cv_table.to_string(index=False))

plt.figure(figsize=(8, 5))
plt.bar(
    comparison_table["Model"],
    comparison_table["Accuracy (%)"],
    color=["steelblue", "darkorange", "seagreen"]
)

plt.title("Model Accuracy Comparison")
plt.xlabel("Model")
plt.ylabel("Test Accuracy (%)")
plt.ylim(0, 100)
plt.tight_layout()
plt.show()


new_students = pd.DataFrame({
    "Study_Hours": [2.0, 4.0, 5.5, 6.5, 7.5],
    "Attendance_Percentage": [55, 65, 75, 85, 95],
    "Assignment_Score": [40, 55, 65, 80, 90],
    "Previous_Exam_Score": [45, 60, 70, 82, 95]
})

new_predictions = new_students.copy()

new_predictions["Logistic Regression"] = [
    "Pass" if value == 1 else "Fail"
    for value in logistic_model.predict(new_students)
]

new_predictions["Decision Tree"] = [
    "Pass" if value == 1 else "Fail"
    for value in tree_model.predict(new_students)
]

new_predictions["KNN"] = [
    "Pass" if value == 1 else "Fail"
    for value in knn_model.predict(new_students)
]

print("\nPredictions for new students:")
print(new_predictions.to_string(index=False))