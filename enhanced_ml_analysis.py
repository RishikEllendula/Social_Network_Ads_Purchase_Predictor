# Enhanced Machine Learning Analysis - WDM Project
# This script includes multiple models, visualizations, and advanced metrics

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, classification_report,
                            roc_curve, auc, roc_auc_score, precision_recall_fscore_support)
from matplotlib.colors import ListedColormap
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*60)
print("ENHANCED ML ANALYSIS - SOCIAL NETWORK ADS PREDICTION")
print("="*60)

# ==========================================
# 1. DATA LOADING AND EXPLORATION
# ==========================================
print("\n📊 LOADING DATA...")
df = pd.read_csv('Social_Network_Ads.csv')

print("\nDataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nClass Distribution:")
print(df['Purchased'].value_counts())
print(f"Purchase Rate: {df['Purchased'].mean()*100:.2f}%")

# ==========================================
# 2. DATA PREPROCESSING
# ==========================================
print("\n🔧 PREPROCESSING DATA...")
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

sc = StandardScaler()
X_train_scaled = sc.fit_transform(X_train)
X_test_scaled = sc.transform(X_test)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# ==========================================
# 3. TRAIN MULTIPLE MODELS
# ==========================================
print("\n🤖 TRAINING MULTIPLE MODELS...")

models = {
    'SVM (RBF Kernel)': SVC(kernel='rbf', random_state=0, probability=True),
    'SVM (Linear Kernel)': SVC(kernel='linear', random_state=0, probability=True),
    'Logistic Regression': LogisticRegression(random_state=0, max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=0),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5)
}

results = {}

for model_name, model in models.items():
    print(f"\nTraining {model_name}...")
    model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_pred = model.predict(X_test_scaled)
    
    # Get probabilities for ROC curve
    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        y_pred_proba = model.decision_function(X_test_scaled)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    # Cross-validation score
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    
    results[model_name] = {
        'model': model,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }
    
    print(f"✓ Accuracy: {accuracy:.4f}")
    print(f"✓ Precision: {precision:.4f}")
    print(f"✓ Recall: {recall:.4f}")
    print(f"✓ F1-Score: {f1:.4f}")
    print(f"✓ ROC AUC: {roc_auc:.4f}")
    print(f"✓ Cross-Val Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# ==========================================
# 4. HYPERPARAMETER TUNING FOR SVM
# ==========================================
print("\n🎯 HYPERPARAMETER TUNING FOR SVM (RBF)...")

param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
    'kernel': ['rbf']
}

grid_search = GridSearchCV(SVC(probability=True, random_state=0), param_grid, cv=5, 
                          scoring='accuracy', n_jobs=-1, verbose=0)
grid_search.fit(X_train_scaled, y_train)

print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best Cross-Validation Score: {grid_search.best_score_:.4f}")

# Update results with tuned SVM
best_svm = grid_search.best_estimator_
y_pred_tuned = best_svm.predict(X_test_scaled)
y_pred_proba_tuned = best_svm.predict_proba(X_test_scaled)[:, 1]

results['SVM (Tuned)'] = {
    'model': best_svm,
    'y_pred': y_pred_tuned,
    'y_pred_proba': y_pred_proba_tuned,
    'accuracy': accuracy_score(y_test, y_pred_tuned),
    'precision': precision_recall_fscore_support(y_test, y_pred_tuned, average='binary')[0],
    'recall': precision_recall_fscore_support(y_test, y_pred_tuned, average='binary')[1],
    'f1': precision_recall_fscore_support(y_test, y_pred_tuned, average='binary')[2],
    'roc_auc': roc_auc_score(y_test, y_pred_proba_tuned),
    'cv_mean': grid_search.best_score_,
    'cv_std': 0,
    'confusion_matrix': confusion_matrix(y_test, y_pred_tuned)
}

# ==========================================
# 5. VISUALIZATIONS
# ==========================================
print("\n📈 CREATING VISUALIZATIONS...")

# Create a comprehensive figure with multiple subplots
fig = plt.figure(figsize=(20, 12))

# 5.1 Model Comparison - Accuracy
ax1 = plt.subplot(2, 3, 1)
model_names = list(results.keys())
accuracies = [results[m]['accuracy'] for m in model_names]
colors = plt.cm.viridis(np.linspace(0, 1, len(model_names)))
bars = ax1.bar(range(len(model_names)), accuracies, color=colors, alpha=0.8)
ax1.set_xticks(range(len(model_names)))
ax1.set_xticklabels(model_names, rotation=45, ha='right')
ax1.set_ylabel('Accuracy')
ax1.set_title('Model Accuracy Comparison', fontweight='bold', fontsize=12)
ax1.set_ylim([0.8, 1.0])
ax1.grid(axis='y', alpha=0.3)
for i, (bar, acc) in enumerate(zip(bars, accuracies)):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
            f'{acc:.3f}', ha='center', va='bottom', fontsize=9)

# 5.2 ROC Curves
ax2 = plt.subplot(2, 3, 2)
for model_name in results.keys():
    fpr, tpr, _ = roc_curve(y_test, results[model_name]['y_pred_proba'])
    roc_auc = results[model_name]['roc_auc']
    ax2.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc:.3f})", linewidth=2)
ax2.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
ax2.set_xlabel('False Positive Rate')
ax2.set_ylabel('True Positive Rate')
ax2.set_title('ROC Curves - All Models', fontweight='bold', fontsize=12)
ax2.legend(loc='lower right', fontsize=8)
ax2.grid(alpha=0.3)

# 5.3 Precision, Recall, F1-Score Comparison
ax3 = plt.subplot(2, 3, 3)
metrics = ['Precision', 'Recall', 'F1-Score']
x = np.arange(len(model_names))
width = 0.25
for i, metric in enumerate(metrics):
    values = [results[m][metric.lower().replace('-', '_')] for m in model_names]
    ax3.bar(x + i*width, values, width, label=metric, alpha=0.8)
ax3.set_xticks(x + width)
ax3.set_xticklabels(model_names, rotation=45, ha='right')
ax3.set_ylabel('Score')
ax3.set_title('Performance Metrics Comparison', fontweight='bold', fontsize=12)
ax3.legend()
ax3.grid(axis='y', alpha=0.3)

# 5.4 Cross-Validation Scores
ax4 = plt.subplot(2, 3, 4)
cv_means = [results[m]['cv_mean'] for m in model_names]
cv_stds = [results[m]['cv_std'] for m in model_names]
ax4.bar(range(len(model_names)), cv_means, yerr=cv_stds, 
       color=colors, alpha=0.8, capsize=5)
ax4.set_xticks(range(len(model_names)))
ax4.set_xticklabels(model_names, rotation=45, ha='right')
ax4.set_ylabel('Cross-Validation Score')
ax4.set_title('5-Fold Cross-Validation Scores', fontweight='bold', fontsize=12)
ax4.grid(axis='y', alpha=0.3)

# 5.5 Confusion Matrix for Best Model
best_model_name = max(results.keys(), key=lambda x: results[x]['accuracy'])
ax5 = plt.subplot(2, 3, 5)
cm = results[best_model_name]['confusion_matrix']
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax5, 
           xticklabels=['Not Purchased', 'Purchased'],
           yticklabels=['Not Purchased', 'Purchased'])
ax5.set_ylabel('True Label')
ax5.set_xlabel('Predicted Label')
ax5.set_title(f'Confusion Matrix - {best_model_name}', fontweight='bold', fontsize=12)

# 5.6 Data Distribution
ax6 = plt.subplot(2, 3, 6)
scatter = ax6.scatter(X_test[:, 0], X_test[:, 1], c=y_test, 
                     cmap='coolwarm', alpha=0.6, edgecolors='k', s=50)
ax6.set_xlabel('Age')
ax6.set_ylabel('Estimated Salary')
ax6.set_title('Test Data Distribution', fontweight='bold', fontsize=12)
plt.colorbar(scatter, ax=ax6, label='Purchased')
ax6.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('model_comparison_dashboard.png', dpi=300, bbox_inches='tight')
print("✓ Saved: model_comparison_dashboard.png")

# 5.7 Decision Boundary Visualization (Fixed - with proper step size)
print("\n📊 Creating Decision Boundary Visualizations...")

fig2, axes = plt.subplots(2, 3, figsize=(20, 12))
axes = axes.ravel()

for idx, model_name in enumerate(results.keys()):
    ax = axes[idx]
    model = results[model_name]['model']
    
    # Use original scale for visualization
    X_set, y_set = X_test, y_test
    
    # Create meshgrid with LARGER step sizes to avoid memory issues
    X1, X2 = np.meshgrid(
        np.arange(start=X_set[:, 0].min() - 5, stop=X_set[:, 0].max() + 5, step=1),
        np.arange(start=X_set[:, 1].min() - 5000, stop=X_set[:, 1].max() + 5000, step=2000)
    )
    
    # Predict on meshgrid points
    Z = model.predict(sc.transform(np.array([X1.ravel(), X2.ravel()]).T))
    Z = Z.reshape(X1.shape)
    
    # Plot decision boundary
    ax.contourf(X1, X2, Z, alpha=0.3, cmap=ListedColormap(['#FF6B6B', '#4ECDC4']))
    
    # Plot data points
    for i, j in enumerate(np.unique(y_set)):
        ax.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                  c=ListedColormap(['#C7254E', '#18BC9C'])(i), 
                  label=f"{'Not Purchased' if j == 0 else 'Purchased'}", 
                  edgecolors='k', s=50, alpha=0.8)
    
    ax.set_xlim(X1.min(), X1.max())
    ax.set_ylim(X2.min(), X2.max())
    ax.set_xlabel('Age', fontweight='bold')
    ax.set_ylabel('Estimated Salary', fontweight='bold')
    ax.set_title(f'{model_name}\nAccuracy: {results[model_name]["accuracy"]:.3f}', 
                fontweight='bold', fontsize=11)
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('decision_boundaries.png', dpi=300, bbox_inches='tight')
print("✓ Saved: decision_boundaries.png")

# ==========================================
# 6. RESULTS SUMMARY
# ==========================================
print("\n" + "="*60)
print("📋 FINAL RESULTS SUMMARY")
print("="*60)

results_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [results[m]['accuracy'] for m in results.keys()],
    'Precision': [results[m]['precision'] for m in results.keys()],
    'Recall': [results[m]['recall'] for m in results.keys()],
    'F1-Score': [results[m]['f1'] for m in results.keys()],
    'ROC AUC': [results[m]['roc_auc'] for m in results.keys()],
    'CV Score': [results[m]['cv_mean'] for m in results.keys()]
})

results_df = results_df.sort_values('Accuracy', ascending=False)
print("\n" + results_df.to_string(index=False))

print(f"\n🏆 BEST MODEL: {results_df.iloc[0]['Model']}")
print(f"   Accuracy: {results_df.iloc[0]['Accuracy']:.4f}")

# ==========================================
# 7. SAVE MODELS
# ==========================================
print("\n💾 SAVING MODELS...")

# Save the best model
joblib.dump(results[best_model_name]['model'], 'best_model.pkl')
joblib.dump(sc, 'scaler.pkl')
print(f"✓ Saved best model: {best_model_name}")
print("✓ Saved scaler")

# Save results summary
results_df.to_csv('model_results_summary.csv', index=False)
print("✓ Saved results summary: model_results_summary.csv")

print("\n" + "="*60)
print("✅ ANALYSIS COMPLETE!")
print("="*60)
print("\nGenerated Files:")
print("  - model_comparison_dashboard.png")
print("  - decision_boundaries.png")
print("  - best_model.pkl")
print("  - scaler.pkl")
print("  - model_results_summary.csv")
