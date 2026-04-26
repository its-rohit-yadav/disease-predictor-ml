import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import pickle

# -------------------------
# Load Dataset 
# -------------------------
train_data = pd.read_csv("dataset/Training.csv")
test_data = pd.read_csv("dataset/Testing.csv")

print("Train Shape:", train_data.shape)
print("Test Shape:", test_data.shape)
# Clean column names
train_data.columns = train_data.columns.str.strip().str.replace(" ", "_")
test_data.columns = test_data.columns.str.strip().str.replace(" ", "_")

# Remove unwanted columns
train_data = train_data.loc[:, ~train_data.columns.str.contains("^Unnamed")]
test_data = test_data.loc[:, ~test_data.columns.str.contains("^Unnamed")]

# -------------------------
# Features & Target
# -------------------------
TARGET = "prognosis"

X_train = train_data.drop(columns=[TARGET])
y_train = train_data[TARGET]

X_test = test_data.drop(columns=[TARGET])
y_test = test_data[TARGET]

# -------------------------
# Encode Labels
# -------------------------
le = LabelEncoder()
y_train = le.fit_transform(y_train)
y_test = le.transform(y_test)

print("Classes:", le.classes_)

print("Train columns:", len(X_train.columns))
print("Test columns:", len(X_test.columns))

print("Missing in test:", set(X_train.columns) - set(X_test.columns))
print("Extra in test:", set(X_test.columns) - set(X_train.columns))
# -------------------------
# Model 1: Decision Tree
# -------------------------
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)
dt_acc = accuracy_score(y_test, dt_pred)

print("Decision Tree Accuracy:", dt_acc)

# -------------------------
# Model 2: Random Forest
# -------------------------
rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

print("Random Forest Accuracy:", rf_acc)

# -------------------------
# Cross Validation (on TRAIN only)
# -------------------------
cv_scores = cross_val_score(rf, X_train, y_train, cv=5)

print("CV Scores:", cv_scores)
print("Mean CV Score:", cv_scores.mean())

# -------------------------
# Graph
# -------------------------
models = ["Decision Tree", "Random Forest"]
accuracies = [dt_acc, rf_acc]

plt.bar(models, accuracies)
plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.show()

# -------------------------
# Select Best Model
# -------------------------
best_model = rf if rf_acc > dt_acc else dt
print("Selected Model:", "Random Forest" if rf_acc > dt_acc else "Decision Tree")

# -------------------------
# Classification Report
# -------------------------
print("\nClassification Report:\n")
print(classification_report(y_test, rf_pred))

# -------------------------
# Save Model + Encoder
# -------------------------
pickle.dump(best_model, open("model/model.pkl", "wb"))
pickle.dump(le, open("model/encoder.pkl", "wb"))

pickle.dump(X_train.columns.tolist(), open("model/features.pkl", "wb"))


print("Model and encoder saved successfully!")