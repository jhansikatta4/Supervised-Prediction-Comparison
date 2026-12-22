# Supervised Prediction Comparison

## 1. Project Overview
This project compares supervised machine learning algorithms for classification and regression tasks. It evaluates different models and compares their prediction performance.

## 2. Objectives
- Compare Logistic Regression, KNN, and SVM for classification.
- Compare Dummy Regression, Linear Regression, and Polynomial Regression.
- Evaluate models using appropriate performance metrics.
- Study how changing model parameters affects prediction performance.

## 3. Datasets

### Classification Dataset
- Dataset: Built-in Wine dataset from Scikit-learn.
- Samples: 178
- Features: 13
- Target: Three wine classes.

### Regression Dataset
- Dataset: Small synthetic delivery-time dataset created for this project.
- Samples: 20
- Features: Distance and preparation time.
- Target: Delivery time.

## 4. Algorithms Used

### Classification
- Logistic Regression
- K-Nearest Neighbours (KNN)
- Support Vector Machine (SVM)

### Regression
- Dummy Regressor
- Linear Regression
- Polynomial Regression

## 5. Evaluation Metrics
- Classification: Accuracy, confusion matrix, and classification report.
- Regression: Mean Absolute Error (MAE) and R² score.

## 6. Controlled Experiments
- Compared KNN values of 3, 5, and 7.
- Compared polynomial regression degrees of 1, 2, and 3.
- Used validation data for model comparison.

## 7. Project Files
- `supervised_prediction.py` – Main implementation.
- `test_supervised_prediction.py` – Test cases.
- `test_report.txt` – Test results.
- `model_results.txt` – Model performance results.
- `requirements.txt` – Required Python libraries.

## 8. How to Run

1. Create and activate a virtual environment.
2. Install dependencies:

   `pip install -r requirements.txt`

3. Run the main program:

   `python supervised_prediction.py`

4. Run the tests:

   `python test_supervised_prediction.py`

## 9. Limitations
- The synthetic regression dataset contains only 20 samples.
- The results may change with different data splits.
- Predictions outside realistic input ranges may not be meaningful.
- The models are intended for educational comparison, not real-world deployment.

## 10. Conclusion
This project demonstrates how supervised learning algorithms can be compared for classification and regression. It also shows how model parameters influence prediction performance.