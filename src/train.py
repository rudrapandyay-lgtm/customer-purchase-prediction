"""
train.py — Run this script ONCE to train the model and save it.
It reads the dataset, preprocesses it, trains a Random Forest model,
and saves it to model/model.pkl for use in the app.
"""

import os
import sys
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Allow importing from src/
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from preprocess import load_data, preprocess

# ── Load & preprocess ────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'online_shoppers.csv')
df = load_data(DATA_PATH)
X, y = preprocess(df)

# ── Train / test split ───────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── Train model ──────────────────────────────────────────────────────────────
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ── Evaluate ─────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy: {acc * 100:.2f}%")
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=["No Purchase", "Purchase"]))

# ── Save model ───────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'model')
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, 'model.pkl')

with open(MODEL_PATH, 'wb') as f:
    pickle.dump(model, f)

print(f"\n💾 Model saved to {MODEL_PATH}")
