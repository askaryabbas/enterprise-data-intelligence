"""Supervised classification: split, pipeline, held-out evaluation, prediction.

Educational use of the public breast cancer dataset; not a medical system.
"""

from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42

data = load_breast_cancer()
names = [str(n) for n in data.target_names]
X, y = data.data, data.target  # X: features, y: labels (0=malignant, 1=benign)
print(
    "X shape:",
    X.shape,
    "| class counts:",
    dict(zip(names, [int((y == 0).sum()), int((y == 1).sum())])),
)

# Stratify keeps the class ratio equal in train and test.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)

# Pipeline: scaler is fitted on training data only -> no test-set leakage.
model = Pipeline(
    [
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
    ]
)

cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1")
print(f"5-fold CV F1 on train: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print(f"Baseline accuracy (always majority): {baseline.score(X_test, y_test):.3f}")
print(f"Model accuracy on held-out test:     {model.score(X_test, y_test):.3f}")

print("\nConfusion matrix (rows=actual, cols=predicted) [malignant, benign]:")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=data.target_names))

sample = X_test[:1]
proba = model.predict_proba(sample)[0]
print(
    "One prediction:",
    names[model.predict(sample)[0]],
    "| probabilities:",
    {n: round(float(p), 3) for n, p in zip(names, proba)},
    "| actual:",
    names[y_test[0]],
)
