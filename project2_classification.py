from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

print("=== Data Classification Using AI ===\n")

# Load Dataset
iris = load_iris()
X = iris.data
y = iris.target

print("Dataset Loaded Successfully")
print("Total Samples:", len(X))
print("Total Features:", len(X[0]))
print()

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))
print()

# Train Model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

print("Model Trained Successfully")
print()

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", round(accuracy * 100, 2), "%")