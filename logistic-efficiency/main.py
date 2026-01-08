import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                             confusion_matrix, roc_curve, auc, classification_report,
                             mean_squared_error, mean_absolute_error, r2_score)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import os
import warnings
warnings.filterwarnings('ignore')

# Create plots directory if it doesn't exist
if not os.path.exists('plots'):
    os.makedirs('plots')

# Set style for better visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)

# ========================================
# 1. LOAD & PREP DATA
# ========================================
print("="*60)
print("LOADING DATA")
print("="*60)

# Read CSV
df = pd.read_csv('sellers_70_failure_modes.csv')

print(f"\nDataset Shape: {df.shape}")
print(f"\nColumns: {df.columns.tolist()}")
print(f"\nFirst 5 rows:")
print(df.head())

print("\n\nData Types:")
print(df.dtypes)

print("\n\nMissing Values:")
print(df.isnull().sum())

print("\n\nBasic Statistics:")
print(df.describe())

# Handle missing values (fill with mean for numeric, mode for categorical)
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if df[col].dtype in ['int64', 'float64']:
            df[col].fillna(df[col].mean(), inplace=True)
        else:
            df[col].fillna(df[col].mode()[0], inplace=True)

print("\n\nMissing values after imputation:")
print(df.isnull().sum())

# Create a copy for encoding
df_encoded = df.copy()

# Drop seller_id as it's just an identifier
df_encoded = df_encoded.drop('seller_id', axis=1)

# Encode categorical variables
label_encoders = {}
categorical_cols = ['failure_modes', 'business_type', 'region', 'product_category', 'payment_mode', 'risk']

for col in categorical_cols:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col])
    label_encoders[col] = le

print("\n\nEncoded Dataset Shape:", df_encoded.shape)
print("Encoded columns:", df_encoded.columns.tolist())

# ========================================
# 2A. RISK CLASSIFICATION
# ========================================
print("\n\n" + "="*60)
print("TASK A: RISK CLASSIFICATION (Binary)")
print("="*60)

# Prepare features and target
X_risk = df_encoded.drop(['risk_value', 'RPN'], axis=1)
y_risk = df_encoded['risk_value']

# Train-test split
X_train_risk, X_test_risk, y_train_risk, y_test_risk = train_test_split(
    X_risk, y_risk, test_size=0.3, random_state=42, stratify=y_risk
)

print(f"\nTraining set: {X_train_risk.shape}")
print(f"Testing set: {X_test_risk.shape}")

# Train Random Forest Classifier
rf_risk = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
rf_risk.fit(X_train_risk, y_train_risk)

# Predictions
y_pred_risk = rf_risk.predict(X_test_risk)
y_pred_proba_risk = rf_risk.predict_proba(X_test_risk)[:, 1]

# Metrics
accuracy_risk = accuracy_score(y_test_risk, y_pred_risk)
precision_risk = precision_score(y_test_risk, y_pred_risk)
recall_risk = recall_score(y_test_risk, y_pred_risk)
f1_risk = f1_score(y_test_risk, y_pred_risk)

print(f"\n--- Risk Classification Metrics ---")
print(f"Accuracy:  {accuracy_risk:.4f}")
print(f"Precision: {precision_risk:.4f}")
print(f"Recall:    {recall_risk:.4f}")
print(f"F1-Score:  {f1_risk:.4f}")

# Confusion Matrix
cm_risk = confusion_matrix(y_test_risk, y_pred_risk)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_risk, annot=True, fmt='d', cmap='Blues', cbar=True)
plt.title('Confusion Matrix - Risk Classification')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('plots/risk_confusion_matrix.png', bbox_inches='tight', dpi=300)
plt.close()
print("\nConfusion matrix saved to plots/risk_confusion_matrix.png")

# ROC Curve
fpr_risk, tpr_risk, _ = roc_curve(y_test_risk, y_pred_proba_risk)
roc_auc_risk = auc(fpr_risk, tpr_risk)

plt.figure(figsize=(8, 6))
plt.plot(fpr_risk, tpr_risk, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc_risk:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Risk Classification')
plt.legend(loc="lower right")
plt.savefig('plots/risk_roc_curve.png', bbox_inches='tight', dpi=300)
plt.close()
print("ROC curve saved to plots/risk_roc_curve.png")

# Feature Importance
feature_importance_risk = pd.DataFrame({
    'feature': X_risk.columns,
    'importance': rf_risk.feature_importances_
}).sort_values('importance', ascending=False)

plt.figure(figsize=(10, 6))
plt.barh(feature_importance_risk['feature'][:10], feature_importance_risk['importance'][:10])
plt.xlabel('Importance')
plt.title('Top 10 Feature Importances - Risk Classification')
plt.gca().invert_yaxis()
plt.savefig('plots/risk_feature_importance.png', bbox_inches='tight', dpi=300)
plt.close()
print("Feature importance saved to plots/risk_feature_importance.png")

# Save predictions
risk_predictions = pd.DataFrame({
    'actual': y_test_risk.values,
    'predicted': y_pred_risk,
    'probability': y_pred_proba_risk
})

# ========================================
# 2A.1 RISK CLASSIFICATION WITH LOGISTIC REGRESSION (LOGIT MODEL)
# ========================================
print("\n\n" + "="*60)
print("TASK A.1: RISK CLASSIFICATION WITH LOGISTIC REGRESSION (LOGIT)")
print("="*60)

# Scale features for Logistic Regression (important for convergence)
scaler_risk = StandardScaler()
X_train_risk_scaled = scaler_risk.fit_transform(X_train_risk)
X_test_risk_scaled = scaler_risk.transform(X_test_risk)

# Train Logistic Regression (Logit Model)
logit_risk = LogisticRegression(random_state=42, max_iter=1000, solver='lbfgs')
logit_risk.fit(X_train_risk_scaled, y_train_risk)

# Predictions
y_pred_logit_risk = logit_risk.predict(X_test_risk_scaled)
y_pred_proba_logit_risk = logit_risk.predict_proba(X_test_risk_scaled)[:, 1]

# Metrics
accuracy_logit_risk = accuracy_score(y_test_risk, y_pred_logit_risk)
precision_logit_risk = precision_score(y_test_risk, y_pred_logit_risk)
recall_logit_risk = recall_score(y_test_risk, y_pred_logit_risk)
f1_logit_risk = f1_score(y_test_risk, y_pred_logit_risk)

print(f"\n--- Logistic Regression (Logit) Risk Classification Metrics ---")
print(f"Accuracy:  {accuracy_logit_risk:.4f}")
print(f"Precision: {precision_logit_risk:.4f}")
print(f"Recall:    {recall_logit_risk:.4f}")
print(f"F1-Score:  {f1_logit_risk:.4f}")

# ROC Curve for Logistic Regression
fpr_logit_risk, tpr_logit_risk, _ = roc_curve(y_test_risk, y_pred_proba_logit_risk)
roc_auc_logit_risk = auc(fpr_logit_risk, tpr_logit_risk)
print(f"ROC AUC:   {roc_auc_logit_risk:.4f}")

# Confusion Matrix
cm_logit_risk = confusion_matrix(y_test_risk, y_pred_logit_risk)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_logit_risk, annot=True, fmt='d', cmap='Reds', cbar=True)
plt.title('Confusion Matrix - Risk Classification (Logistic Regression)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('plots/risk_confusion_matrix_logit.png', bbox_inches='tight', dpi=300)
plt.close()
print("\nConfusion matrix saved to plots/risk_confusion_matrix_logit.png")

# ROC Curve Comparison: Random Forest vs Logistic Regression
plt.figure(figsize=(8, 6))
plt.plot(fpr_risk, tpr_risk, color='darkorange', lw=2, 
         label=f'Random Forest (AUC = {roc_auc_risk:.2f})')
plt.plot(fpr_logit_risk, tpr_logit_risk, color='darkblue', lw=2, 
         label=f'Logistic Regression (AUC = {roc_auc_logit_risk:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison: Random Forest vs Logistic Regression')
plt.legend(loc="lower right")
plt.savefig('plots/risk_roc_comparison.png', bbox_inches='tight', dpi=300)
plt.close()
print("ROC comparison saved to plots/risk_roc_comparison.png")

# Feature Importance (Coefficients) for Logistic Regression
# Note: Logistic Regression uses coefficients, not feature importance
feature_coefficients_logit = pd.DataFrame({
    'feature': X_risk.columns,
    'coefficient': logit_risk.coef_[0],
    'abs_coefficient': np.abs(logit_risk.coef_[0])
}).sort_values('abs_coefficient', ascending=False)

plt.figure(figsize=(10, 6))
plt.barh(feature_coefficients_logit['feature'][:10], 
         feature_coefficients_logit['coefficient'][:10])
plt.xlabel('Coefficient Value')
plt.title('Top 10 Feature Coefficients - Logistic Regression (Risk Classification)')
plt.gca().invert_yaxis()
plt.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
plt.savefig('plots/risk_feature_coefficients_logit.png', bbox_inches='tight', dpi=300)
plt.close()
print("Feature coefficients saved to plots/risk_feature_coefficients_logit.png")

# Save Logistic Regression predictions
risk_predictions_logit = pd.DataFrame({
    'actual': y_test_risk.values,
    'predicted': y_pred_logit_risk,
    'probability': y_pred_proba_logit_risk
})

# Model Comparison Summary
print("\n--- MODEL COMPARISON: Random Forest vs Logistic Regression ---")
print(f"{'Metric':<20} {'Random Forest':<20} {'Logistic Regression':<20}")
print("-" * 60)
print(f"{'Accuracy':<20} {accuracy_risk:<20.4f} {accuracy_logit_risk:<20.4f}")
print(f"{'Precision':<20} {precision_risk:<20.4f} {precision_logit_risk:<20.4f}")
print(f"{'Recall':<20} {recall_risk:<20.4f} {recall_logit_risk:<20.4f}")
print(f"{'F1-Score':<20} {f1_risk:<20.4f} {f1_logit_risk:<20.4f}")
print(f"{'ROC AUC':<20} {roc_auc_risk:<20.4f} {roc_auc_logit_risk:<20.4f}")

# ========================================
# 2B. RPN REGRESSION
# ========================================
print("\n\n" + "="*60)
print("TASK B: RPN REGRESSION")
print("="*60)

# Prepare features and target
X_rpn = df_encoded.drop(['RPN', 'risk_value'], axis=1)
y_rpn = df_encoded['RPN']

# Train-test split
X_train_rpn, X_test_rpn, y_train_rpn, y_test_rpn = train_test_split(
    X_rpn, y_rpn, test_size=0.3, random_state=42
)

print(f"\nTraining set: {X_train_rpn.shape}")
print(f"Testing set: {X_test_rpn.shape}")

# Train Random Forest Regressor
rf_rpn = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
rf_rpn.fit(X_train_rpn, y_train_rpn)

# Predictions
y_pred_rpn = rf_rpn.predict(X_test_rpn)

# Metrics
rmse_rpn = np.sqrt(mean_squared_error(y_test_rpn, y_pred_rpn))
mae_rpn = mean_absolute_error(y_test_rpn, y_pred_rpn)
r2_rpn = r2_score(y_test_rpn, y_pred_rpn)

print(f"\n--- RPN Regression Metrics ---")
print(f"RMSE: {rmse_rpn:.4f}")
print(f"MAE:  {mae_rpn:.4f}")
print(f"R²:   {r2_rpn:.4f}")

# Scatter plot: Predicted vs Actual
plt.figure(figsize=(8, 6))
plt.scatter(y_test_rpn, y_pred_rpn, alpha=0.6, edgecolors='k')
plt.plot([y_test_rpn.min(), y_test_rpn.max()], [y_test_rpn.min(), y_test_rpn.max()], 'r--', lw=2)
plt.xlabel('Actual RPN')
plt.ylabel('Predicted RPN')
plt.title('RPN Regression: Predicted vs Actual')
plt.savefig('plots/rpn_predicted_vs_actual.png', bbox_inches='tight', dpi=300)
plt.close()
print("\nScatter plot saved to plots/rpn_predicted_vs_actual.png")

# Feature Importance
feature_importance_rpn = pd.DataFrame({
    'feature': X_rpn.columns,
    'importance': rf_rpn.feature_importances_
}).sort_values('importance', ascending=False)

plt.figure(figsize=(10, 6))
plt.barh(feature_importance_rpn['feature'][:10], feature_importance_rpn['importance'][:10])
plt.xlabel('Importance')
plt.title('Top 10 Feature Importances - RPN Regression')
plt.gca().invert_yaxis()
plt.savefig('plots/rpn_feature_importance.png', bbox_inches='tight', dpi=300)
plt.close()
print("Feature importance saved to plots/rpn_feature_importance.png")

# Save predictions
rpn_predictions = pd.DataFrame({
    'actual': y_test_rpn.values,
    'predicted': y_pred_rpn
})

# ========================================
# 2C. FAILURE MODE CLASSIFICATION (Multiclass)
# ========================================
print("\n\n" + "="*60)
print("TASK C: FAILURE MODE CLASSIFICATION (Multiclass)")
print("="*60)

# Prepare features and target
X_failure = df_encoded.drop(['failure_modes', 'RPN', 'risk_value'], axis=1)
y_failure = df_encoded['failure_modes']

# Train-test split
X_train_failure, X_test_failure, y_train_failure, y_test_failure = train_test_split(
    X_failure, y_failure, test_size=0.3, random_state=42, stratify=y_failure
)

print(f"\nTraining set: {X_train_failure.shape}")
print(f"Testing set: {X_test_failure.shape}")

# Train Random Forest Classifier
rf_failure = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
rf_failure.fit(X_train_failure, y_train_failure)

# Predictions
y_pred_failure = rf_failure.predict(X_test_failure)

# Classification Report
print("\n--- Failure Mode Classification Report ---")
print(classification_report(y_test_failure, y_pred_failure))

# Confusion Matrix
cm_failure = confusion_matrix(y_test_failure, y_pred_failure)
plt.figure(figsize=(10, 8))
sns.heatmap(cm_failure, annot=True, fmt='d', cmap='Greens', cbar=True)
plt.title('Confusion Matrix - Failure Mode Classification')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('plots/failure_mode_confusion_matrix.png', bbox_inches='tight', dpi=300)
plt.close()
print("\nConfusion matrix saved to plots/failure_mode_confusion_matrix.png")

# Feature Importance
feature_importance_failure = pd.DataFrame({
    'feature': X_failure.columns,
    'importance': rf_failure.feature_importances_
}).sort_values('importance', ascending=False)

plt.figure(figsize=(10, 6))
plt.barh(feature_importance_failure['feature'][:10], feature_importance_failure['importance'][:10])
plt.xlabel('Importance')
plt.title('Top 10 Feature Importances - Failure Mode Classification')
plt.gca().invert_yaxis()
plt.savefig('plots/failure_mode_feature_importance.png', bbox_inches='tight', dpi=300)
plt.close()
print("Feature importance saved to plots/failure_mode_feature_importance.png")

# Save predictions
failure_predictions = pd.DataFrame({
    'actual': y_test_failure.values,
    'predicted': y_pred_failure
})

# ========================================
# 2C.1 FAILURE MODE CLASSIFICATION WITH LOGISTIC REGRESSION (MULTINOMIAL LOGIT)
# ========================================
print("\n\n" + "="*60)
print("TASK C.1: FAILURE MODE CLASSIFICATION WITH LOGISTIC REGRESSION (MULTINOMIAL LOGIT)")
print("="*60)

# Scale features for Logistic Regression
scaler_failure = StandardScaler()
X_train_failure_scaled = scaler_failure.fit_transform(X_train_failure)
X_test_failure_scaled = scaler_failure.transform(X_test_failure)

# Train Multinomial Logistic Regression (for multiclass)
logit_failure = LogisticRegression(random_state=42, max_iter=1000, 
                                    solver='lbfgs', multi_class='multinomial')
logit_failure.fit(X_train_failure_scaled, y_train_failure)

# Predictions
y_pred_logit_failure = logit_failure.predict(X_test_failure_scaled)
y_pred_proba_logit_failure = logit_failure.predict_proba(X_test_failure_scaled)

# Classification Report
print("\n--- Failure Mode Classification Report (Logistic Regression) ---")
print(classification_report(y_test_failure, y_pred_logit_failure))

# Metrics
accuracy_logit_failure = accuracy_score(y_test_failure, y_pred_logit_failure)

# Confusion Matrix
cm_logit_failure = confusion_matrix(y_test_failure, y_pred_logit_failure)
plt.figure(figsize=(10, 8))
sns.heatmap(cm_logit_failure, annot=True, fmt='d', cmap='Oranges', cbar=True)
plt.title('Confusion Matrix - Failure Mode Classification (Logistic Regression)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('plots/failure_mode_confusion_matrix_logit.png', bbox_inches='tight', dpi=300)
plt.close()
print("\nConfusion matrix saved to plots/failure_mode_confusion_matrix_logit.png")

# Feature Coefficients (average absolute coefficients across all classes)
# For multiclass, we get coefficients for each class
feature_coefficients_logit_failure = pd.DataFrame({
    'feature': X_failure.columns,
    'avg_abs_coefficient': np.abs(logit_failure.coef_).mean(axis=0)
}).sort_values('avg_abs_coefficient', ascending=False)

plt.figure(figsize=(10, 6))
plt.barh(feature_coefficients_logit_failure['feature'][:10], 
         feature_coefficients_logit_failure['avg_abs_coefficient'][:10])
plt.xlabel('Average Absolute Coefficient')
plt.title('Top 10 Feature Coefficients - Logistic Regression (Failure Mode Classification)')
plt.gca().invert_yaxis()
plt.savefig('plots/failure_mode_feature_coefficients_logit.png', bbox_inches='tight', dpi=300)
plt.close()
print("Feature coefficients saved to plots/failure_mode_feature_coefficients_logit.png")

# Save Logistic Regression predictions
failure_predictions_logit = pd.DataFrame({
    'actual': y_test_failure.values,
    'predicted': y_pred_logit_failure
})

# Model Comparison Summary
print("\n--- MODEL COMPARISON: Random Forest vs Logistic Regression (Failure Mode) ---")
print(f"{'Metric':<30} {'Random Forest':<20} {'Logistic Regression':<20}")
print("-" * 70)
print(f"{'Overall Accuracy':<30} {accuracy_score(y_test_failure, y_pred_failure):<20.4f} {accuracy_logit_failure:<20.4f}")

# ========================================
# 2D. CLUSTERING (Unsupervised)
# ========================================
print("\n\n" + "="*60)
print("TASK D: CLUSTERING WITH K-MEANS")
print("="*60)

# Prepare data for clustering
X_cluster = df_encoded.drop(['risk_value', 'RPN'], axis=1)

# Elbow Method to find optimal K
inertias = []
k_range = range(2, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_cluster)
    inertias.append(kmeans.inertia_)

# Plot Elbow Method
plt.figure(figsize=(8, 6))
plt.plot(k_range, inertias, marker='o', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal K')
plt.grid(True)
plt.savefig('plots/elbow_method.png', bbox_inches='tight', dpi=300)
plt.close()
print("\nElbow method plot saved to plots/elbow_method.png")

# Choose optimal K (using elbow at k=4 as a reasonable default)
optimal_k = 4
print(f"\nUsing K = {optimal_k} clusters")

# Fit KMeans with optimal K
kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
cluster_labels = kmeans_final.fit_predict(X_cluster)

# Add cluster labels to dataframe
df_clustered = df_encoded.copy()
df_clustered['cluster'] = cluster_labels

print("\nCluster Sizes:")
print(df_clustered['cluster'].value_counts().sort_index())

# Reduce to 2D using PCA for visualization
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_cluster)

# Plot clusters
plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='viridis', 
                     alpha=0.6, edgecolors='k', s=50)
plt.colorbar(scatter, label='Cluster')
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
plt.title(f'K-Means Clustering (K={optimal_k}) - PCA Visualization')
plt.savefig('plots/clustering_pca.png', bbox_inches='tight', dpi=300)
plt.close()
print("\nCluster visualization saved to plots/clustering_pca.png")

# Cluster labels for export
cluster_results = pd.DataFrame({
    'cluster': cluster_labels
})

# ========================================
# FAILURE MODE RISK ANALYSIS
# ========================================
print("\n\n" + "="*60)
print("FAILURE MODE RISK ANALYSIS")
print("="*60)

# Perform failure mode risk analysis using ORIGINAL df (before encoding)
failure_risk_analysis = df.groupby('failure_modes').agg({
    'risk_value': ['sum', 'mean', 'count'],
    'RPN': 'mean',
    'S (severity)': 'mean',
    'O (occurrence)': 'mean',
    'D (detection)': 'mean'
}).round(3)

# Flatten column names
failure_risk_analysis.columns = ['High_Risk_Count', 'Risk_Rate', 'Total_Count', 
                                   'Avg_RPN', 'Avg_Severity', 'Avg_Occurrence', 'Avg_Detection']

# Calculate risk percentage
failure_risk_analysis['Risk_Percentage'] = (failure_risk_analysis['Risk_Rate'] * 100).round(1)

# Sort by risk rate
failure_risk_analysis = failure_risk_analysis.sort_values('Risk_Rate', ascending=False)

# Reset index to make failure_modes a column
failure_risk_analysis = failure_risk_analysis.reset_index()

print("\nFailure Mode Risk Analysis:")
print(failure_risk_analysis)

# Identify highest risk failure mode
highest_risk_mode = failure_risk_analysis.iloc[0]['failure_modes']
highest_risk_rate = failure_risk_analysis.iloc[0]['Risk_Percentage']

print(f"\n🚨 HIGHEST RISK INDICATOR: {highest_risk_mode}")
print(f"   Risk Rate: {highest_risk_rate}%")
print(f"   High Risk Cases: {int(failure_risk_analysis.iloc[0]['High_Risk_Count'])} out of {int(failure_risk_analysis.iloc[0]['Total_Count'])}")
print(f"   Avg RPN: {failure_risk_analysis.iloc[0]['Avg_RPN']:.1f}")
print(f"   Avg Severity: {failure_risk_analysis.iloc[0]['Avg_Severity']:.2f}")
print(f"   Avg Occurrence: {failure_risk_analysis.iloc[0]['Avg_Occurrence']:.2f}")

# ========================================
# VISUALIZATIONS FOR FAILURE MODE RISK
# ========================================

# 1. Risk Rate Bar Chart
plt.figure(figsize=(12, 8))
colors = ['#d32f2f' if i == 0 else '#1976d2' for i in range(len(failure_risk_analysis))]
bars = plt.barh(failure_risk_analysis['failure_modes'], 
                failure_risk_analysis['Risk_Percentage'], 
                color=colors, edgecolor='black', linewidth=1.2)
plt.xlabel('Risk Rate (%)', fontsize=12, fontweight='bold')
plt.ylabel('Failure Modes', fontsize=12, fontweight='bold')
plt.title('Failure Mode Risk Rate Ranking', fontsize=14, fontweight='bold', pad=20)
plt.axvline(x=50, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='50% Threshold')

# Add value labels on bars
for i, bar in enumerate(bars):
    width = bar.get_width()
    plt.text(width + 1, bar.get_y() + bar.get_height()/2, 
             f'{width:.1f}%', 
             ha='left', va='center', fontsize=10, fontweight='bold')

plt.legend()
plt.tight_layout()
plt.savefig('plots/failure_mode_risk_rate.png', bbox_inches='tight', dpi=300)
plt.close()
print("\n✓ Risk rate chart saved to plots/failure_mode_risk_rate.png")

# 2. Average RPN Comparison
plt.figure(figsize=(12, 8))
colors_rpn = ['#ff6b6b' if i == 0 else '#4ecdc4' for i in range(len(failure_risk_analysis))]
bars = plt.barh(failure_risk_analysis['failure_modes'], 
                failure_risk_analysis['Avg_RPN'], 
                color=colors_rpn, edgecolor='black', linewidth=1.2)
plt.xlabel('Average RPN', fontsize=12, fontweight='bold')
plt.ylabel('Failure Modes', fontsize=12, fontweight='bold')
plt.title('Average RPN by Failure Mode', fontsize=14, fontweight='bold', pad=20)

# Add value labels
for i, bar in enumerate(bars):
    width = bar.get_width()
    plt.text(width + 2, bar.get_y() + bar.get_height()/2, 
             f'{width:.1f}', 
             ha='left', va='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('plots/failure_mode_avg_rpn.png', bbox_inches='tight', dpi=300)
plt.close()
print("✓ Average RPN chart saved to plots/failure_mode_avg_rpn.png")

# 3. Risk Count Distribution
fig, ax = plt.subplots(figsize=(12, 8))
x = np.arange(len(failure_risk_analysis))
width = 0.35

bars1 = ax.bar(x - width/2, failure_risk_analysis['High_Risk_Count'], 
               width, label='High Risk', color='#e74c3c', edgecolor='black')
bars2 = ax.bar(x + width/2, 
               failure_risk_analysis['Total_Count'] - failure_risk_analysis['High_Risk_Count'], 
               width, label='Low Risk', color='#2ecc71', edgecolor='black')

ax.set_xlabel('Failure Modes', fontsize=12, fontweight='bold')
ax.set_ylabel('Count', fontsize=12, fontweight='bold')
ax.set_title('High Risk vs Low Risk Count by Failure Mode', fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(failure_risk_analysis['failure_modes'], rotation=45, ha='right')
ax.legend()
plt.tight_layout()
plt.savefig('plots/failure_mode_risk_distribution.png', bbox_inches='tight', dpi=300)
plt.close()
print("✓ Risk distribution chart saved to plots/failure_mode_risk_distribution.png")

# 4. Multi-metric Comparison (RPN, Severity, Occurrence)
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# RPN
axes[0].barh(failure_risk_analysis['failure_modes'], 
             failure_risk_analysis['Avg_RPN'], 
             color='#3498db', edgecolor='black')
axes[0].set_xlabel('Avg RPN', fontweight='bold')
axes[0].set_title('Average RPN', fontweight='bold')
axes[0].invert_yaxis()

# Severity
axes[1].barh(failure_risk_analysis['failure_modes'], 
             failure_risk_analysis['Avg_Severity'], 
             color='#e74c3c', edgecolor='black')
axes[1].set_xlabel('Avg Severity', fontweight='bold')
axes[1].set_title('Average Severity (S)', fontweight='bold')
axes[1].set_yticks([])

# Occurrence
axes[2].barh(failure_risk_analysis['failure_modes'], 
             failure_risk_analysis['Avg_Occurrence'], 
             color='#f39c12', edgecolor='black')
axes[2].set_xlabel('Avg Occurrence', fontweight='bold')
axes[2].set_title('Average Occurrence (O)', fontweight='bold')
axes[2].set_yticks([])

plt.suptitle('Failure Mode Metrics Comparison', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('plots/failure_mode_metrics_comparison.png', bbox_inches='tight', dpi=300)
plt.close()
print("✓ Metrics comparison chart saved to plots/failure_mode_metrics_comparison.png")

# 5. Bubble Chart: Risk Rate vs RPN vs Total Count
plt.figure(figsize=(12, 8))
scatter = plt.scatter(failure_risk_analysis['Risk_Percentage'], 
                     failure_risk_analysis['Avg_RPN'],
                     s=failure_risk_analysis['Total_Count']*10,
                     c=failure_risk_analysis['Risk_Percentage'],
                     cmap='RdYlGn_r',
                     alpha=0.6,
                     edgecolors='black',
                     linewidth=2)

# Add labels for each point
for idx, row in failure_risk_analysis.iterrows():
    plt.annotate(row['failure_modes'], 
                (row['Risk_Percentage'], row['Avg_RPN']),
                xytext=(5, 5), textcoords='offset points',
                fontsize=9, fontweight='bold')

plt.xlabel('Risk Rate (%)', fontsize=12, fontweight='bold')
plt.ylabel('Average RPN', fontsize=12, fontweight='bold')
plt.title('Failure Mode Risk Analysis: Risk Rate vs RPN\n(Bubble size = Total Count)', 
          fontsize=14, fontweight='bold', pad=20)
plt.colorbar(scatter, label='Risk Rate (%)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plots/failure_mode_bubble_chart.png', bbox_inches='tight', dpi=300)
plt.close()
print("✓ Bubble chart saved to plots/failure_mode_bubble_chart.png")

# 6. Heatmap of all metrics
plt.figure(figsize=(12, 8))
heatmap_data = failure_risk_analysis[['failure_modes', 'Risk_Percentage', 'Avg_RPN', 
                                       'Avg_Severity', 'Avg_Occurrence', 'Avg_Detection']].set_index('failure_modes')

# Normalize data for better visualization
scaler = MinMaxScaler()
heatmap_normalized = pd.DataFrame(
    scaler.fit_transform(heatmap_data),
    columns=heatmap_data.columns,
    index=heatmap_data.index
)

sns.heatmap(heatmap_normalized, annot=heatmap_data.values, fmt='.1f', 
            cmap='RdYlGn_r', cbar_kws={'label': 'Normalized Score'},
            linewidths=1, linecolor='black')
plt.title('Failure Mode Metrics Heatmap\n(Normalized Values with Actual Annotations)', 
          fontsize=14, fontweight='bold', pad=20)
plt.xlabel('Metrics', fontsize=12, fontweight='bold')
plt.ylabel('Failure Modes', fontsize=12, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('plots/failure_mode_heatmap.png', bbox_inches='tight', dpi=300)
plt.close()
print("✓ Heatmap saved to plots/failure_mode_heatmap.png")

# ========================================
# 3. EXPORT RESULTS TO EXCEL
# ========================================
print("\n\n" + "="*60)
print("EXPORTING RESULTS TO EXCEL")
print("="*60)

with pd.ExcelWriter('ml_outputs.xlsx', engine='openpyxl') as writer:
    # Sheet 1: Failure Mode Risk Analysis (FIRST SHEET - MOST IMPORTANT)
    failure_risk_analysis.to_excel(writer, sheet_name='failure_mode_risk_analysis', index=False)
    
    # Sheet 2: Key Insights Summary
    insights_summary = pd.DataFrame({
        'Metric': ['Highest Risk Failure Mode', 'Risk Rate (%)', 'High Risk Cases', 
                   'Total Cases', 'Average RPN', 'Average Severity', 'Average Occurrence'],
        'Value': [
            highest_risk_mode,
            f"{highest_risk_rate}%",
            int(failure_risk_analysis.iloc[0]['High_Risk_Count']),
            int(failure_risk_analysis.iloc[0]['Total_Count']),
            f"{failure_risk_analysis.iloc[0]['Avg_RPN']:.1f}",
            f"{failure_risk_analysis.iloc[0]['Avg_Severity']:.2f}",
            f"{failure_risk_analysis.iloc[0]['Avg_Occurrence']:.2f}"
        ]
    })
    insights_summary.to_excel(writer, sheet_name='key_insights_summary', index=False)
    
    # Sheet 3: Risk Classification Predictions
    risk_predictions.to_excel(writer, sheet_name='risk_classification_predictions', index=False)
    
    # Sheet 4: RPN Regression Predictions
    rpn_predictions.to_excel(writer, sheet_name='rpn_regression_predictions', index=False)
    
    # Sheet 5: Failure Mode Predictions
    failure_predictions.to_excel(writer, sheet_name='failure_mode_predictions', index=False)
    
    # Sheet 6: Cluster Labels
    cluster_results.to_excel(writer, sheet_name='cluster_labels', index=False)
    
    # Sheet 7-9: Feature Importances (Random Forest)
    feature_importance_risk.to_excel(writer, sheet_name='risk_feature_importances', index=False)
    feature_importance_rpn.to_excel(writer, sheet_name='rpn_feature_importances', index=False)
    feature_importance_failure.to_excel(writer, sheet_name='failure_feature_importances', index=False)
    
    # Sheet 10-11: Logistic Regression Predictions
    risk_predictions_logit.to_excel(writer, sheet_name='risk_classification_logit', index=False)
    failure_predictions_logit.to_excel(writer, sheet_name='failure_mode_logit', index=False)
    
    # Sheet 12-13: Logistic Regression Coefficients
    feature_coefficients_logit.to_excel(writer, sheet_name='risk_coefficients_logit', index=False)
    feature_coefficients_logit_failure.to_excel(writer, sheet_name='failure_coefficients_logit', index=False)
    
    # Sheet 14: Model Comparison Summary
    model_comparison = pd.DataFrame({
        'Task': ['Risk Classification', 'Risk Classification', 'Failure Mode Classification', 'Failure Mode Classification'],
        'Model': ['Random Forest', 'Logistic Regression', 'Random Forest', 'Logistic Regression'],
        'Accuracy': [accuracy_risk, accuracy_logit_risk, 
                     accuracy_score(y_test_failure, y_pred_failure), accuracy_logit_failure],
        'Precision': [precision_risk, precision_logit_risk, np.nan, np.nan],
        'Recall': [recall_risk, recall_logit_risk, np.nan, np.nan],
        'F1_Score': [f1_risk, f1_logit_risk, np.nan, np.nan],
        'ROC_AUC': [roc_auc_risk, roc_auc_logit_risk, np.nan, np.nan]
    })
    model_comparison.to_excel(writer, sheet_name='model_comparison', index=False)

print("\n✓ All results exported to ml_outputs.xlsx")
print("\nExcel Sheets Created:")
print("  1. failure_mode_risk_analysis - Complete risk analysis")
print("  2. key_insights_summary - Highest risk failure mode details")
print("  3. risk_classification_predictions (Random Forest)")
print("  4. rpn_regression_predictions")
print("  5. failure_mode_predictions (Random Forest)")
print("  6. cluster_labels")
print("  7. risk_feature_importances (Random Forest)")
print("  8. rpn_feature_importances")
print("  9. failure_feature_importances (Random Forest)")
print("  10. risk_classification_logit - Logistic Regression predictions")
print("  11. failure_mode_logit - Logistic Regression predictions")
print("  12. risk_coefficients_logit - Logistic Regression coefficients")
print("  13. failure_coefficients_logit - Logistic Regression coefficients")
print("  14. model_comparison - RF vs Logit comparison")

# ========================================
# 4. FINAL SUMMARY
# ========================================
print("\n\n" + "="*60)
print("MODEL INSIGHTS SUMMARY")
print("="*60)

print("\n--- RISK CLASSIFICATION (Random Forest) ---")
print(f"  Accuracy:  {accuracy_risk:.4f}")
print(f"  ROC AUC:   {roc_auc_risk:.4f}")
print(f"  Top 3 Features: {', '.join(feature_importance_risk['feature'][:3].tolist())}")

print("\n--- RISK CLASSIFICATION (Logistic Regression) ---")
print(f"  Accuracy:  {accuracy_logit_risk:.4f}")
print(f"  ROC AUC:   {roc_auc_logit_risk:.4f}")
print(f"  Top 3 Features: {', '.join(feature_coefficients_logit['feature'][:3].tolist())}")

print("\n--- RPN REGRESSION ---")
print(f"  R² Score:       {r2_rpn:.4f}")
print(f"  RMSE:           {rmse_rpn:.4f}")
print(f"  Top 3 Features: {', '.join(feature_importance_rpn['feature'][:3].tolist())}")

print("\n--- FAILURE MODE CLASSIFICATION (Random Forest) ---")
print(f"  Number of Classes: {len(np.unique(y_failure))}")
print(f"  Overall Accuracy:  {accuracy_score(y_test_failure, y_pred_failure):.4f}")
print(f"  Top 3 Features:    {', '.join(feature_importance_failure['feature'][:3].tolist())}")

print("\n--- FAILURE MODE CLASSIFICATION (Logistic Regression) ---")
print(f"  Number of Classes: {len(np.unique(y_failure))}")
print(f"  Overall Accuracy:  {accuracy_logit_failure:.4f}")
print(f"  Top 3 Features:    {', '.join(feature_coefficients_logit_failure['feature'][:3].tolist())}")
print("\n--- CLUSTERING ---")
print(f"  Number of Clusters: {optimal_k}")
print(f"  PCA Explained Variance: {pca.explained_variance_ratio_.sum():.2%}")
print("\n--- FAILURE MODE RISK ANALYSIS ---")
print(f"  🚨 Highest Risk: {highest_risk_mode}")
print(f"  Risk Rate: {highest_risk_rate}%")
print(f"  Avg RPN: {failure_risk_analysis.iloc[0]['Avg_RPN']:.1f}")
print("\n" + "="*60)
print("SCRIPT COMPLETED SUCCESSFULLY")
print("="*60)
print("\nOutputs Generated:")
print("  1. Excel file: ml_outputs.xlsx (14 sheets)")
print("  2. Plots folder: plots/ (contains 20+ visualizations)")
print("\nVisualization Files:")
print("  • Risk Classification (RF): confusion_matrix, roc_curve, feature_importance")
print("  • Risk Classification (Logit): confusion_matrix, roc_curve, coefficients, comparison")
print("  • RPN Regression: predicted_vs_actual, feature_importance")
print("  • Failure Mode (RF): confusion_matrix, feature_importance")
print("  • Failure Mode (Logit): confusion_matrix, coefficients")
print("  • Clustering: elbow_method, pca_visualization")
print("  • Failure Risk: risk_rate, avg_rpn, distribution, metrics, bubble, heatmap")
print("="*60)
