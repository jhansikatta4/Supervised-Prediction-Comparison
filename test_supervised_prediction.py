import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score

# Test 1: Classification prediction
wine = load_wine()
X = wine.data
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000)
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

assert len(predictions) == len(y_test)
assert set(predictions).issubset(set(y))

print("Test 1: Classification prediction - PASSED")

# Test 2: Classification accuracy
accuracy = accuracy_score(y_test, predictions)

assert 0 <= accuracy <= 1

print("Test 2: Classification accuracy - PASSED")

# Test 3: Regression prediction
X_reg = np.array([
    [2, 5], [3, 6], [4, 5], [5, 8],
    [6, 7], [7, 9], [8, 8], [9, 10],
    [10, 9], [11, 11], [12, 10], [13, 12],
    [14, 11], [15, 13], [16, 12], [17, 14],
    [18, 13], [19, 15], [20, 14], [21, 16]
])

y_reg = np.array([
    15, 18, 20, 23, 25, 28, 30, 33, 35, 38,
    40, 43, 45, 48, 50, 53, 55, 58, 60, 63
])

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

reg_model = LinearRegression()
reg_model.fit(X_train_reg, y_train_reg)

reg_predictions = reg_model.predict(X_test_reg)

assert len(reg_predictions) == len(y_test_reg)

print("Test 3: Regression prediction - PASSED")

# Test 4: Duplicate input gives identical predictions
duplicate_input = np.array([[5, 8], [5, 8]])
duplicate_predictions = reg_model.predict(duplicate_input)

assert np.isclose(duplicate_predictions[0], duplicate_predictions[1])

print("Test 4: Duplicate input - PASSED")

print("\nAll tests completed successfully.")
# Generate test report

report = """
SUPERVISED PREDICTION COMPARISON - TEST REPORT

Test Case ID: TC01
Input: Wine dataset test samples
Expected: Predictions count matches test samples
Actual: Prediction count matched
Result: PASSED

Test Case ID: TC02
Input: Classification accuracy
Expected: Accuracy between 0 and 1
Actual: Accuracy was within the valid range
Result: PASSED

Test Case ID: TC03
Input: Synthetic delivery dataset
Expected: Regression prediction count matches test samples
Actual: Prediction count matched
Result: PASSED

Test Case ID: TC04
Input: Two identical delivery inputs
Expected: Both predictions should be identical
Actual: Both predictions were identical
Result: PASSED

Overall Status: ALL TESTS PASSED
"""

with open("test_report.txt", "w") as file:
    file.write(report)

print("Test report saved successfully.")