"""
train.py
--------
Trains two models on phishing.csv and saves the best one as model.pkl

  1. Random Forest       (main model)
  2. Logistic Regression (for comparison)

Run:  python train.py
"""

import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # lets us save plots without opening a window
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

from features import extract_features, FEATURE_NAMES

# ------------------------------------------------------------------
# STEP 1: Load the dataset
# ------------------------------------------------------------------
df = pd.read_csv("phishing.csv")
df.columns = [c.strip().lower() for c in df.columns]      # make column names lowercase

# Some Kaggle datasets call the columns 'URL' and 'Label' with text labels.
# Convert text labels to numbers: 0 = Legit, 1 = Phishing
if not pd.api.types.is_numeric_dtype(df["label"]):
    df["label"] = df["label"].str.strip().str.lower().map(
        {"good": 0, "legitimate": 0, "legit": 0, "benign": 0,
         "bad": 1, "phishing": 1, "malicious": 1})
df = df.dropna(subset=["url", "label"])
df["label"] = df["label"].astype(int)

# Clean 1: remove duplicate URLs (the same link can appear many times)
df = df.drop_duplicates(subset="url")

# Clean 2: remove broken rows that contain strange non-readable characters
df = df[df["url"].astype(str).str.fullmatch(r"[\x21-\x7e]+")]

# Optional: for a very big dataset you can use only some rows to train faster,
# e.g. MAX_ROWS = 100000. None means: use all rows.
MAX_ROWS = None
if MAX_ROWS and len(df) > MAX_ROWS:
    df = df.sample(MAX_ROWS, random_state=42)

print("Rows loaded:", len(df))
print("Legit:", (df["label"] == 0).sum(), "| Phishing:", (df["label"] == 1).sum())

# ------------------------------------------------------------------
# STEP 2: Convert every URL into numbers (features)
# ------------------------------------------------------------------
feature_rows = [extract_features(u) for u in df["url"]]
X = pd.DataFrame(feature_rows)[FEATURE_NAMES]     # keep the column order fixed
y = df["label"]

# ------------------------------------------------------------------
# STEP 3: Split into training data (80%) and testing data (20%)
# ------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ------------------------------------------------------------------
# STEP 4: Create the two models
# ------------------------------------------------------------------
models = {
    # min_samples_leaf=20 keeps the trees small, so model.pkl stays a small file.
    "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=20,
                                            n_jobs=-1, random_state=42),
    # Logistic Regression works better when numbers are on the same scale,
    # so we add a StandardScaler before it.
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
}

# ------------------------------------------------------------------
# STEP 5: Train, test and print the results
# ------------------------------------------------------------------
results = {}
trained = {}
output_lines = []

for name, model in models.items():
    model.fit(X_train, y_train)                 # learn from the training data
    pred = model.predict(X_test)                # predict on data it has never seen

    results[name] = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1-Score": f1_score(y_test, pred),
    }
    trained[name] = model
    cm = confusion_matrix(y_test, pred)

    text = "\n=== " + name + " ===\n"
    for metric, value in results[name].items():
        text += "{:<10}: {:.4f}\n".format(metric, value)
    text += "Confusion Matrix (rows = real, columns = predicted):\n"
    text += "                 Pred Legit   Pred Phishing\n"
    text += "Real Legit       {:<12} {}\n".format(cm[0][0], cm[0][1])
    text += "Real Phishing    {:<12} {}\n".format(cm[1][0], cm[1][1])
    print(text)
    output_lines.append(text)

    # Save the confusion matrix as a picture (useful for the report)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Legit", "Phishing"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Legit", "Phishing"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Real"); ax.set_title(name)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center",
                    color="white" if cm[i][j] > cm.max() / 2 else "black", fontsize=14)
    fig.tight_layout()
    fig.savefig("confusion_" + name.lower().replace(" ", "_") + ".png", dpi=150)
    plt.close(fig)

# ------------------------------------------------------------------
# STEP 6: Which features did the Random Forest find most useful?
# ------------------------------------------------------------------
importances = trained["Random Forest"].feature_importances_
importance_df = pd.Series(importances, index=FEATURE_NAMES).sort_values(ascending=False)
text = "\nFeature importance (Random Forest):\n"
for feature, value in importance_df.items():
    text += "{:<18} {:.3f}\n".format(feature, value)
print(text)
output_lines.append(text)

# ------------------------------------------------------------------
# STEP 7: Compare and save the best model (highest F1-Score)
# ------------------------------------------------------------------
best_name = max(results, key=lambda n: results[n]["F1-Score"])
print("BEST MODEL:", best_name)
joblib.dump(trained[best_name], "model.pkl", compress=3)   # compress=3 makes the file smaller
print("Saved as model.pkl")

output_lines.append("\nBEST MODEL: " + best_name + "\n")
with open("results.txt", "w") as f:
    f.write("".join(output_lines))
