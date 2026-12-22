
# Supervised Prediction Comparison Project

# Import required library
from sklearn.datasets import load_wine

# Load the Wine dataset
wine = load_wine()

# Display dataset information
print("WINE DATASET ANALYSIS")
print("---------------------")

print("Total samples:", wine.data.shape[0])
print("Total features:", wine.data.shape[1])
print("Wine classes:", wine.target_names)

print("\nFirst 5 samples:")
print(wine.data[:5])

print("\nFirst 5 target values:")
print(wine.target[:5])

# Step 6: Split the dataset

from sklearn.model_selection import train_test_split

# Separate input features and target
X = wine.data
y = wine.target

# Split into training (60%) and temporary data (40%)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)

# Split temporary data into validation (20%) and testing (20%)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

# Display dataset sizes
print("\nDATASET SPLIT")
print("---------------------")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

# Step 7: Logistic Regression Classification

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Create Logistic Regression model
logistic_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000)
)

# Train the model
logistic_model.fit(X_train, y_train)

# Predict validation data
logistic_predictions = logistic_model.predict(X_val)

# Calculate accuracy
logistic_accuracy = accuracy_score(
    y_val, logistic_predictions
)

# Display results
print("\nLOGISTIC REGRESSION RESULTS")
print("---------------------------")
print("Validation Accuracy:",
      round(logistic_accuracy * 100, 2), "%")

# Step 8: KNN Classification

from sklearn.neighbors import KNeighborsClassifier

# Create KNN model
knn_model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

# Train the model
knn_model.fit(X_train, y_train)

# Predict validation data
knn_predictions = knn_model.predict(X_val)

# Calculate accuracy
knn_accuracy = accuracy_score(y_val, knn_predictions)

# Display results
print("\nKNN CLASSIFICATION RESULTS")
print("--------------------------")
print("Validation Accuracy:",
      round(knn_accuracy * 100, 2), "%")

# Step 9: Compare Classification Models

print("\nCLASSIFICATION MODEL COMPARISON")
print("--------------------------------")

print("Logistic Regression:",
      round(logistic_accuracy * 100, 2), "%")

print("KNN:",
      round(knn_accuracy * 100, 2), "%")

# Select the better model
if logistic_accuracy >= knn_accuracy:
    best_model = logistic_model
    best_model_name = "Logistic Regression"
    best_accuracy = logistic_accuracy
else:
    best_model = knn_model
    best_model_name = "KNN"
    best_accuracy = knn_accuracy

print("\nSelected Model:", best_model_name)
print("Best Validation Accuracy:",
      round(best_accuracy * 100, 2), "%")

# Step 10: SVM Classification

from sklearn.svm import SVC

# Create SVM model
svm_model = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf")
)

# Train the model
svm_model.fit(X_train, y_train)

# Predict validation data
svm_predictions = svm_model.predict(X_val)

# Calculate accuracy
svm_accuracy = accuracy_score(y_val, svm_predictions)

# Display results
print("\nSVM CLASSIFICATION RESULTS")
print("--------------------------")
print("Validation Accuracy:",
      round(svm_accuracy * 100, 2), "%")

# Step 11: Compare all Classification Models

print("\nFINAL CLASSIFICATION COMPARISON")
print("--------------------------------")

print("Logistic Regression:",
      round(logistic_accuracy * 100, 2), "%")

print("KNN:",
      round(knn_accuracy * 100, 2), "%")

print("SVM:",
      round(svm_accuracy * 100, 2), "%")

# Select the best model based on validation accuracy
models = {
    "Logistic Regression": (logistic_model, logistic_accuracy),
    "KNN": (knn_model, knn_accuracy),
    "SVM": (svm_model, svm_accuracy)
}

best_model_name = max(
    models, key=lambda name: models[name][1]
)

best_model = models[best_model_name][0]
best_accuracy = models[best_model_name][1]

print("\nSelected Classification Model:",
      best_model_name)

print("Best Validation Accuracy:",
      round(best_accuracy * 100, 2), "%")

# Step 12: Final Classification Testing

from sklearn.metrics import classification_report, confusion_matrix

# Predict using held-out test data
test_predictions = best_model.predict(X_test)

# Calculate test accuracy
test_accuracy = accuracy_score(y_test, test_predictions)

print("\nFINAL CLASSIFICATION TEST RESULTS")
print("---------------------------------")

print("Selected Model:", best_model_name)

print("Test Accuracy:",
      round(test_accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, test_predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

# Check prediction shape
print("\nPrediction Shape:", test_predictions.shape)

# Step 13: Create Synthetic Delivery Dataset

import numpy as np
import pandas as pd

# Create delivery dataset
delivery_data = {
    "distance_km": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                    12, 13, 14, 15, 16, 17, 18, 19, 20, 21],

    "preparation_time": [5, 6, 5, 8, 7, 9, 8, 10, 9, 11,
                         10, 12, 11, 13, 12, 14, 13, 15, 14, 16],

    "delivery_time": [15, 18, 20, 23, 25, 28, 30, 33, 35, 38,
                      40, 43, 45, 48, 50, 53, 55, 58, 60, 63]
}

# Convert into DataFrame
delivery_df = pd.DataFrame(delivery_data)

# Display dataset
print("\nDELIVERY TIME DATASET")
print("---------------------")
print(delivery_df)

print("\nTotal delivery records:", len(delivery_df))
print("Dataset columns:", delivery_df.columns.tolist())

# Step 14: Split Regression Dataset

from sklearn.model_selection import train_test_split

# Select input features and target
X_reg = delivery_df[["distance_km", "preparation_time"]]
y_reg = delivery_df["delivery_time"]

# Split into training (60%) and temporary data (40%)
X_reg_train, X_reg_temp, y_reg_train, y_reg_temp = train_test_split(
    X_reg, y_reg, test_size=0.4, random_state=42
)

# Split temporary data into validation (20%) and testing (20%)
X_reg_val, X_reg_test, y_reg_val, y_reg_test = train_test_split(
    X_reg_temp, y_reg_temp, test_size=0.5, random_state=42
)

# Display dataset sizes
print("\nREGRESSION DATASET SPLIT")
print("------------------------")
print("Training samples:", len(X_reg_train))
print("Validation samples:", len(X_reg_val))
print("Testing samples:", len(X_reg_test))

# Step 15: Dummy Regression Model

from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Create Dummy Regressor
dummy_model = DummyRegressor(strategy="mean")

# Train the model
dummy_model.fit(X_reg_train, y_reg_train)

# Predict validation data
dummy_predictions = dummy_model.predict(X_reg_val)

# Calculate evaluation metrics
dummy_mae = mean_absolute_error(
    y_reg_val, dummy_predictions
)

dummy_r2 = r2_score(
    y_reg_val, dummy_predictions
)

# Display results
print("\nDUMMY REGRESSION RESULTS")
print("------------------------")
print("Mean Absolute Error:", round(dummy_mae, 2))
print("R2 Score:", round(dummy_r2, 2))

# Step 16: Linear Regression Model

from sklearn.linear_model import LinearRegression

# Create Linear Regression model
linear_model = LinearRegression()

# Train the model
linear_model.fit(X_reg_train, y_reg_train)

# Predict validation data
linear_predictions = linear_model.predict(X_reg_val)

# Calculate evaluation metrics
linear_mae = mean_absolute_error(
    y_reg_val, linear_predictions
)

linear_r2 = r2_score(
    y_reg_val, linear_predictions
)

# Display results
print("\nLINEAR REGRESSION RESULTS")
print("-------------------------")
print("Mean Absolute Error:", round(linear_mae, 2))
print("R2 Score:", round(linear_r2, 2))

# Step 17: Polynomial Regression Model

from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

# Create Polynomial Regression pipeline
polynomial_model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    LinearRegression()
)

# Train the model
polynomial_model.fit(X_reg_train, y_reg_train)

# Predict validation data
polynomial_predictions = polynomial_model.predict(X_reg_val)

# Calculate evaluation metrics
polynomial_mae = mean_absolute_error(
    y_reg_val, polynomial_predictions
)

polynomial_r2 = r2_score(
    y_reg_val, polynomial_predictions
)

# Display results
print("\nPOLYNOMIAL REGRESSION RESULTS")
print("-----------------------------")
print("Mean Absolute Error:", round(polynomial_mae, 2))
print("R2 Score:", round(polynomial_r2, 2))

# Step 18: Regression Model Comparison

print("\nREGRESSION MODEL COMPARISON")
print("---------------------------")

print("Dummy Regressor")
print("MAE:", round(dummy_mae, 2))
print("R2 Score:", round(dummy_r2, 2))

print("\nLinear Regression")
print("MAE:", round(linear_mae, 2))
print("R2 Score:", round(linear_r2, 2))

print("\nPolynomial Regression")
print("MAE:", round(polynomial_mae, 2))
print("R2 Score:", round(polynomial_r2, 2))

# Select the model with the lowest validation MAE
regression_models = {
    "Dummy Regressor": (dummy_model, dummy_mae),
    "Linear Regression": (linear_model, linear_mae),
    "Polynomial Regression": (polynomial_model, polynomial_mae)
}

best_regression_name = min(
    regression_models,
    key=lambda name: regression_models[name][1]
)

best_regression_model = regression_models[
    best_regression_name
][0]

print("\nSelected Regression Model:",
      best_regression_name)

print("Lowest Validation MAE:",
      round(regression_models[best_regression_name][1], 2))

# Step 19: Final Regression Testing

# Predict using held-out test data
regression_test_predictions = best_regression_model.predict(
    X_reg_test
)

# Calculate test metrics
regression_test_mae = mean_absolute_error(
    y_reg_test, regression_test_predictions
)

regression_test_r2 = r2_score(
    y_reg_test, regression_test_predictions
)

# Display results
print("\nFINAL REGRESSION TEST RESULTS")
print("-----------------------------")

print("Selected Model:", best_regression_name)

print("Test MAE:",
      round(regression_test_mae, 2), "minutes")

print("Test R2 Score:",
      round(regression_test_r2, 2))

print("\nActual Delivery Times:")
print(y_reg_test.to_numpy())

print("\nPredicted Delivery Times:")
print(regression_test_predictions)

print("\nPrediction Shape:",
      regression_test_predictions.shape)

# Step 20: Boundary Testing

print("\nBOUNDARY TESTING")
print("----------------")

# Test 1: Empty input
try:
    empty_input = np.empty((0, 2))
    empty_prediction = best_regression_model.predict(empty_input)
    print("Empty Input: Output shape", empty_prediction.shape)
except ValueError:
    print("Empty Input: Handled with ValueError")

# Test 2: Single input
single_input = pd.DataFrame({
    "distance_km": [5],
    "preparation_time": [8]
})

single_prediction = best_regression_model.predict(single_input)
print("Single Input: Prediction", single_prediction)

# Test 3: Zero values
zero_input = pd.DataFrame({
    "distance_km": [0],
    "preparation_time": [0]
})

zero_prediction = best_regression_model.predict(zero_input)
print("Zero Input: Prediction", zero_prediction)

# Test 4: Negative values
negative_input = pd.DataFrame({
    "distance_km": [-2],
    "preparation_time": [-5]
})

negative_prediction = best_regression_model.predict(negative_input)
print("Negative Input: Prediction", negative_prediction)

# Test 5: Duplicate inputs
duplicate_input = pd.DataFrame({
    "distance_km": [5, 5],
    "preparation_time": [8, 8]
})

duplicate_prediction = best_regression_model.predict(duplicate_input)
print("Duplicate Inputs: Predictions", duplicate_prediction)

# Step 21: Save Model Results

with open("model_results.txt", "w") as file:

    file.write("SUPERVISED PREDICTION COMPARISON\n")
    file.write("================================\n\n")

    file.write("CLASSIFICATION RESULTS\n")
    file.write("----------------------\n")

    file.write(f"Logistic Regression Accuracy: {logistic_accuracy:.4f}\n")
    file.write(f"KNN Accuracy: {knn_accuracy:.4f}\n")
    file.write(f"SVM Accuracy: {svm_accuracy:.4f}\n")

    file.write(f"Selected Model: {best_model_name}\n")
    file.write(f"Test Accuracy: {test_accuracy:.4f}\n\n")

    file.write("REGRESSION RESULTS\n")
    file.write("------------------\n")

    file.write(f"Dummy MAE: {dummy_mae:.4f}\n")
    file.write(f"Linear Regression MAE: {linear_mae:.4f}\n")
    file.write(f"Polynomial Regression MAE: {polynomial_mae:.4f}\n")

    file.write(f"Selected Model: {best_regression_name}\n")
    file.write(f"Test MAE: {regression_test_mae:.4f}\n")
    file.write(f"Test R2 Score: {regression_test_r2:.4f}\n")

print("\nResults saved successfully in model_results.txt")
# Controlled variation: Compare KNN values

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

knn_values = [3, 5, 7]

print("\nKNN Parameter Comparison")

for k in knn_values:
    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k)
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)

    print(f"KNN k={k}: Validation Accuracy = {accuracy:.4f}")
# Controlled variation: Compare polynomial degrees

from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

degrees = [1, 2, 3]

print("\nPolynomial Regression Comparison")

for degree in degrees:
    model = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        LinearRegression()
    )

    model.fit(X_reg_train, y_reg_train)

    predictions = model.predict(X_reg_val)

    mae = mean_absolute_error(y_reg_val, predictions)

    print(f"Degree {degree}: Validation MAE = {mae:.4f}")
    # Save actual and predicted values

with open("outputs/predictions.txt", "w") as file:

    file.write("CLASSIFICATION PREDICTIONS\n")
    file.write("--------------------------\n")

    for actual, predicted in zip(y_test, test_predictions):
        file.write(f"Actual: {actual}, Predicted: {predicted}\n")

    file.write("\nREGRESSION PREDICTIONS\n")
    file.write("----------------------\n")

    for actual, predicted in zip(y_reg_test, regression_test_predictions):
        file.write(f"Actual: {actual}, Predicted: {predicted:.2f}\n")

print("Predictions saved successfully.")