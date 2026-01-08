# Logistic Regression (Logit Model) Integration Guide

## Overview
This document explains how Logistic Regression (Logit Model) has been integrated into the FMEA analysis code and how to use it.

## What is Logistic Regression?
Logistic Regression (also called Logit Model) is a statistical method used for:
- **Binary Classification**: Predicting one of two outcomes (e.g., High Risk vs Low Risk)
- **Multiclass Classification**: Predicting one of multiple categories (e.g., different failure modes)

Unlike Random Forest (which uses decision trees), Logistic Regression:
- Uses a **linear model** with a sigmoid/logistic function
- Provides **coefficients** that show the relationship between features and outcomes
- Is **interpretable** - you can see exactly how each feature affects the prediction
- Is **faster** to train and predict
- Requires **feature scaling** for optimal performance

## Where is Logistic Regression Used in This Code?

### 1. **Risk Classification (Binary) - Section 2A.1**
- **Task**: Predict if a seller has High Risk (1) or Low Risk (0)
- **Model**: Binary Logistic Regression
- **Location**: After Random Forest Risk Classification
- **Output**: 
  - Predictions and probabilities
  - Confusion matrix
  - ROC curve
  - Feature coefficients (showing which features increase/decrease risk)
  - Comparison with Random Forest

### 2. **Failure Mode Classification (Multiclass) - Section 2C.1**
- **Task**: Predict which failure mode category a seller belongs to
- **Model**: Multinomial Logistic Regression
- **Location**: After Random Forest Failure Mode Classification
- **Output**:
  - Predictions for each failure mode
  - Confusion matrix
  - Feature coefficients (averaged across all classes)
  - Comparison with Random Forest

## Key Features Added

### 1. **Feature Scaling**
```python
scaler_risk = StandardScaler()
X_train_risk_scaled = scaler_risk.fit_transform(X_train_risk)
X_test_risk_scaled = scaler_risk.transform(X_test_risk)
```
- **Why**: Logistic Regression works better with normalized features
- **Method**: StandardScaler (mean=0, std=1)

### 2. **Model Training**
```python
logit_risk = LogisticRegression(random_state=42, max_iter=1000, solver='lbfgs')
logit_risk.fit(X_train_risk_scaled, y_train_risk)
```
- **Parameters**:
  - `max_iter=1000`: Maximum iterations for convergence
  - `solver='lbfgs'`: Optimization algorithm (good for small-medium datasets)
  - `multi_class='multinomial'`: For multiclass problems

### 3. **Feature Coefficients**
- **Binary**: Shows how each feature affects the log-odds of high risk
- **Multiclass**: Shows average importance across all classes
- **Interpretation**:
  - **Positive coefficient**: Feature increases the probability of the outcome
  - **Negative coefficient**: Feature decreases the probability
  - **Larger absolute value**: Stronger effect

## Advantages of Using Logistic Regression

### 1. **Interpretability** ⭐⭐⭐⭐⭐
- **Coefficients** show exactly how each feature affects predictions
- Easy to explain to non-technical stakeholders
- Can identify which factors are most important for risk

### 2. **Speed** ⭐⭐⭐⭐⭐
- **Faster training** than Random Forest (especially on large datasets)
- **Faster predictions** (single linear calculation vs multiple trees)
- Good for real-time applications

### 3. **Statistical Foundation** ⭐⭐⭐⭐
- Based on **maximum likelihood estimation**
- Provides **confidence intervals** and **p-values** (can be extended)
- Well-understood statistical properties

### 4. **Probability Estimates** ⭐⭐⭐⭐⭐
- Provides **calibrated probabilities** (often better than Random Forest)
- Can set custom **decision thresholds**
- Useful for risk assessment where probability matters

### 5. **Less Overfitting** ⭐⭐⭐⭐
- Less prone to overfitting than complex models
- Good performance on small datasets
- Regularization can be easily added (L1/L2)

## When to Use Logistic Regression vs Random Forest

| Aspect | Logistic Regression | Random Forest |
|--------|-------------------|---------------|
| **Interpretability** | ⭐⭐⭐⭐⭐ Excellent | ⭐⭐⭐ Moderate |
| **Accuracy** | ⭐⭐⭐ Good | ⭐⭐⭐⭐⭐ Excellent |
| **Speed** | ⭐⭐⭐⭐⭐ Very Fast | ⭐⭐⭐ Moderate |
| **Non-linear Relationships** | ⭐⭐ Limited | ⭐⭐⭐⭐⭐ Excellent |
| **Feature Interactions** | ⭐⭐ Limited | ⭐⭐⭐⭐⭐ Automatic |
| **Small Datasets** | ⭐⭐⭐⭐⭐ Excellent | ⭐⭐⭐ Good |
| **Large Datasets** | ⭐⭐⭐⭐ Good | ⭐⭐⭐⭐⭐ Excellent |
| **Probability Calibration** | ⭐⭐⭐⭐⭐ Excellent | ⭐⭐⭐ Moderate |

## Output Files Generated

### Excel Sheets (New)
1. **risk_classification_logit**: Logistic Regression predictions for risk
2. **failure_mode_logit**: Logistic Regression predictions for failure modes
3. **risk_coefficients_logit**: Feature coefficients for risk classification
4. **failure_coefficients_logit**: Feature coefficients for failure mode classification
5. **model_comparison**: Side-by-side comparison of RF vs Logit

### Plots (New)
1. **risk_confusion_matrix_logit.png**: Confusion matrix for Logit risk classification
2. **risk_roc_comparison.png**: ROC curve comparing RF vs Logit
3. **risk_feature_coefficients_logit.png**: Feature coefficients visualization
4. **failure_mode_confusion_matrix_logit.png**: Confusion matrix for Logit failure mode
5. **failure_mode_feature_coefficients_logit.png**: Feature coefficients visualization

## How to Interpret Coefficients

### Example Interpretation:
If `business_type` has a coefficient of **+0.5**:
- A one-unit increase in `business_type` increases the log-odds of high risk by 0.5
- This translates to approximately **e^0.5 ≈ 1.65x** higher odds of high risk

If `RPN` has a coefficient of **-0.3**:
- A one-unit increase in `RPN` decreases the log-odds of high risk by 0.3
- This suggests lower RPN values are associated with higher risk (or vice versa)

## Usage Tips

1. **Feature Scaling**: Always scale features before using Logistic Regression
2. **Multicollinearity**: Check for highly correlated features (can affect coefficients)
3. **Class Imbalance**: Use `class_weight='balanced'` if classes are imbalanced
4. **Regularization**: Add `penalty='l1'` or `penalty='l2'` to prevent overfitting
5. **Threshold Tuning**: Adjust decision threshold based on business needs (default is 0.5)

## Example: Adding Regularization

```python
# L2 Regularization (Ridge)
logit_risk = LogisticRegression(
    random_state=42, 
    max_iter=1000, 
    solver='lbfgs',
    penalty='l2',
    C=1.0  # Inverse of regularization strength (smaller = stronger)
)

# L1 Regularization (Lasso) - for feature selection
logit_risk = LogisticRegression(
    random_state=42, 
    max_iter=1000, 
    solver='liblinear',  # Required for L1
    penalty='l1',
    C=1.0
)
```

## Summary

Logistic Regression has been successfully integrated into your code as an alternative/complementary model to Random Forest. It provides:

✅ **Better interpretability** for understanding risk factors
✅ **Faster training and prediction** times
✅ **Statistical foundation** for risk analysis
✅ **Calibrated probabilities** for decision-making
✅ **Direct comparison** with Random Forest results

The code now outputs both Random Forest and Logistic Regression results, allowing you to choose the best model for your specific needs or use both for ensemble predictions.

