import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, confusion_matrix
import joblib

FEATURES = ["total_commits", "churn", "n_authors", "commit_density"]

def load_and_prepare(path="file_features.csv"):
    df = pd.read_csv(path)

    # Noise hata do: jin files ko sirf 1-2 baar hi touch kiya gaya, unka pattern reliable nahi hai
    df = df[df["total_commits"] >= 3].copy()

    # Simple label: agar bugfix_ratio threshold se zyada hai, to risky (1), warna safe (0)
    THRESHOLD = 0.10
    df["risky"] = (df["bugfix_ratio"] > THRESHOLD).astype(int)

    return df

def train_and_evaluate(df):
    X = df[FEATURES]
    y = df["risky"]

    print("Risky vs Safe split:")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200, max_depth=6, class_weight="balanced", random_state=42
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    print("\n--- Evaluation ---")
    print("AUC:", round(roc_auc_score(y_test, probs), 3))
    print("Precision:", round(precision_score(y_test, preds, zero_division=0), 3))
    print("Recall:", round(recall_score(y_test, preds, zero_division=0), 3))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))

    print("\n--- Feature importance ---")
    importances = pd.Series(model.feature_importances_, index=FEATURES)
    print(importances.sort_values(ascending=False))

    joblib.dump(model, "debtsense_model.pkl")
    print("\nModel saved as debtsense_model.pkl")

    return model

if __name__ == "__main__":
    df = load_and_prepare()
    train_and_evaluate(df)