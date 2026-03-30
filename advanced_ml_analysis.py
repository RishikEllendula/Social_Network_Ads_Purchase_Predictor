# Advanced Machine Learning Analysis - WDM Project
# Includes Neural Networks, Gradient Boosting, and Feature Engineering

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, classification_report,
                            roc_curve, auc, roc_auc_score, precision_recall_fscore_support)
from sklearn.tree import DecisionTreeClassifier
from matplotlib.colors import ListedColormap
import joblib
import warnings
warnings.filterwarnings('ignore')

# Removed XGBoost and LightGBM - focusing on core 5 models only

# Set style for better-looking plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("🚀 ADVANCED ML ANALYSIS - SOCIAL NETWORK ADS PREDICTION")
print("="*80)

# ==========================================
# 1. DATA LOADING AND EXPLORATION
# ==========================================
print("\n📊 LOADING DATA...")
df = pd.read_csv('Social_Network_Ads.csv')

print(f"\n✓ Dataset Shape: {df.shape}")
print(f"✓ Features: {list(df.columns)}")
print(f"\n📈 Class Distribution:")
print(df['Purchased'].value_counts())
print(f"Purchase Rate: {df['Purchased'].mean()*100:.2f}%")

# Check for missing values
print(f"\n🔍 Missing Values: {df.isnull().sum().sum()}")

# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================
print("\n🔧 FEATURE ENGINEERING...")

# Create additional features
df['Age_Salary_Ratio'] = df['Age'] / (df['EstimatedSalary'] / 1000)
df['Age_Squared'] = df['Age'] ** 2
df['Salary_Squared'] = df['EstimatedSalary'] ** 2
df['Age_Salary_Product'] = df['Age'] * df['EstimatedSalary']

print("✓ Created engineered features:")
print("  - Age_Salary_Ratio")
print("  - Age_Squared")
print("  - Salary_Squared")
print("  - Age_Salary_Product")

# Prepare features
feature_cols = ['Age', 'EstimatedSalary', 'Age_Salary_Ratio', 'Age_Squared', 
                'Salary_Squared', 'Age_Salary_Product']
X = df[feature_cols].values
y = df['Purchased'].values

# ==========================================
# 3. DATA PREPROCESSING
# ==========================================
print("\n🔧 PREPROCESSING DATA...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

sc = StandardScaler()
X_train_scaled = sc.fit_transform(X_train)
X_test_scaled = sc.transform(X_test)

print(f"✓ Training set: {X_train.shape[0]} samples")
print(f"✓ Test set: {X_test.shape[0]} samples")
print(f"✓ Features: {X_train.shape[1]}")

# ==========================================
# 4. TRAIN MULTIPLE ADVANCED MODELS
# ==========================================
print("\n🤖 TRAINING ADVANCED MODELS...")

# Select 5 most suitable models for binary classification on small dataset
# Both SVM variants as requested - RBF for non-linear, Linear for linear boundaries
# Random Forest - robust ensemble method
# Logistic Regression - strong baseline for binary classification
# Gradient Boosting - powerful for structured/tabular data
models = {
    'SVM (RBF)': SVC(kernel='rbf', random_state=0, probability=True, C=10, gamma=0.1),
    'SVM (Linear)': SVC(kernel='linear', random_state=0, probability=True),
    'Logistic Regression': LogisticRegression(random_state=0, max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=200, random_state=0, max_depth=10),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=0)
}

results = {}
feature_importances = {}

for model_name, model in models.items():
    print(f"\n🔄 Training {model_name}...")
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
    
    # Calculate learning curve
    train_sizes, train_scores, val_scores = learning_curve(
        model, X_train_scaled, y_train, cv=5, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10), random_state=0
    )
    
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
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'train_sizes': train_sizes,
        'train_scores_mean': train_scores.mean(axis=1),
        'train_scores_std': train_scores.std(axis=1),
        'val_scores_mean': val_scores.mean(axis=1),
        'val_scores_std': val_scores.std(axis=1)
    }
    
    # Extract feature importances if available
    if hasattr(model, 'feature_importances_'):
        feature_importances[model_name] = model.feature_importances_
    elif hasattr(model, 'coef_'):
        feature_importances[model_name] = np.abs(model.coef_[0])
    
    print(f"  ✓ Accuracy: {accuracy:.4f}")
    print(f"  ✓ Precision: {precision:.4f}")
    print(f"  ✓ Recall: {recall:.4f}")
    print(f"  ✓ F1-Score: {f1:.4f}")
    print(f"  ✓ ROC AUC: {roc_auc:.4f}")
    print(f"  ✓ Cross-Val: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# ==========================================
# 5. DATA EXPLORATION VISUALIZATIONS
# ==========================================
print("\n� CREATING DATA EXPLORATION VISUALIZATIONS...")

# 5.1 Unique Value Counts for All Features
print("  📈 Generating value counts visualization...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Age distribution
axes[0].hist(df['Age'], bins=30, color='#667eea', alpha=0.7, edgecolor='black')
axes[0].set_xlabel('Age', fontweight='bold', fontsize=12)
axes[0].set_ylabel('Frequency', fontweight='bold', fontsize=12)
axes[0].set_title('Age Distribution', fontweight='bold', fontsize=14)
axes[0].grid(alpha=0.3)

# Salary distribution
axes[1].hist(df['EstimatedSalary'], bins=30, color='#f093fb', alpha=0.7, edgecolor='black')
axes[1].set_xlabel('Estimated Salary', fontweight='bold', fontsize=12)
axes[1].set_ylabel('Frequency', fontweight='bold', fontsize=12)
axes[1].set_title('Estimated Salary Distribution', fontweight='bold', fontsize=14)
axes[1].grid(alpha=0.3)

# Summary statistics
summary_text = f"Dataset Summary:\n\n"
summary_text += f"Total Samples: {len(df)}\n"
summary_text += f"Age Range: {df['Age'].min()} - {df['Age'].max()}\n"
summary_text += f"Avg Age: {df['Age'].mean():.1f}\n\n"
summary_text += f"Salary Range: ${df['EstimatedSalary'].min():,.0f} - ${df['EstimatedSalary'].max():,.0f}\n"
summary_text += f"Avg Salary: ${df['EstimatedSalary'].mean():,.0f}\n\n"
summary_text += f"Purchase Rate: {df['Purchased'].mean()*100:.1f}%"

axes[2].text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
axes[2].axis('off')
axes[2].set_title('Summary Statistics', fontweight='bold', fontsize=14)

plt.tight_layout()
plt.savefig('01_value_counts.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: 01_value_counts.png")
plt.close()

# 5.2 Countplot for Purchased Column
print("  📊 Generating purchased countplot...")
fig, ax = plt.subplots(figsize=(10, 6))

purchased_counts = df['Purchased'].value_counts()
colors = ['#ef4444', '#10b981']
bars = ax.bar(['Not Purchased (0)', 'Purchased (1)'], purchased_counts.values, 
              color=colors, alpha=0.8, edgecolor='black', linewidth=2)

# Add value labels on bars
for i, (bar, count) in enumerate(zip(bars, purchased_counts.values)):
    percentage = (count / len(df)) * 100
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
           f'{count}\n({percentage:.1f}%)', 
           ha='center', va='bottom', fontsize=14, fontweight='bold')

ax.set_ylabel('Count', fontweight='bold', fontsize=14)
ax.set_xlabel('Purchase Status', fontweight='bold', fontsize=14)
ax.set_title('Distribution of Purchase Status', fontweight='bold', fontsize=16)
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(0, max(purchased_counts.values) * 1.15)

plt.tight_layout()
plt.savefig('02_purchased_countplot.png', dpi=300, bbox_inches='tight')
print("  ✓ Saved: 02_purchased_countplot.png")
plt.close()

# ==========================================
# 6. INDIVIDUAL MODEL PERFORMANCE GRAPHS
# ==========================================
print("\n📈 CREATING INDIVIDUAL MODEL VISUALIZATIONS...")

for idx, model_name in enumerate(results.keys(), start=1):
    print(f"  📊 Generating graphs for {model_name}...")
    
    # Create a figure with 4 subplots for each model
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(f'{model_name} - Performance Analysis', 
                fontweight='bold', fontsize=18, y=0.995)
    
    # 6.1 Confusion Matrix
    ax1 = plt.subplot(2, 2, 1)
    cm = results[model_name]['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
               xticklabels=['Not Purchased', 'Purchased'],
               yticklabels=['Not Purchased', 'Purchased'],
               cbar_kws={'label': 'Count'})
    ax1.set_ylabel('True Label', fontweight='bold', fontsize=11)
    ax1.set_xlabel('Predicted Label', fontweight='bold', fontsize=11)
    ax1.set_title('Confusion Matrix', fontweight='bold', fontsize=12)
    
    # 6.2 ROC Curve
    ax2 = plt.subplot(2, 2, 2)
    fpr, tpr, _ = roc_curve(y_test, results[model_name]['y_pred_proba'])
    roc_auc = results[model_name]['roc_auc']
    ax2.plot(fpr, tpr, color='#667eea', linewidth=3, label=f'ROC (AUC = {roc_auc:.3f})')
    ax2.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random')
    ax2.set_xlabel('False Positive Rate', fontweight='bold', fontsize=11)
    ax2.set_ylabel('True Positive Rate', fontweight='bold', fontsize=11)
    ax2.set_title('ROC Curve', fontweight='bold', fontsize=12)
    ax2.legend(loc='lower right', fontsize=10)
    ax2.grid(alpha=0.3)
    
    # 6.3 Performance Metrics Bar Chart
    ax3 = plt.subplot(2, 2, 3)
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC AUC']
    values = [results[model_name]['accuracy'], results[model_name]['precision'],
             results[model_name]['recall'], results[model_name]['f1'],
             results[model_name]['roc_auc']]
    colors_bars = plt.cm.viridis(np.linspace(0, 1, len(metrics)))
    bars = ax3.barh(metrics, values, color=colors_bars, alpha=0.8, edgecolor='black')
    
    for i, (bar, val) in enumerate(zip(bars, values)):
        ax3.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', ha='left', va='center', fontsize=10, fontweight='bold')
    
    ax3.set_xlabel('Score', fontweight='bold', fontsize=11)
    ax3.set_title('Performance Metrics', fontweight='bold', fontsize=12)
    ax3.set_xlim([0, 1.1])
    ax3.grid(axis='x', alpha=0.3)
    
    # 6.4 Learning Curve
    ax4 = plt.subplot(2, 2, 4)
    train_sizes = results[model_name]['train_sizes']
    train_mean = results[model_name]['train_scores_mean']
    train_std = results[model_name]['train_scores_std']
    val_mean = results[model_name]['val_scores_mean']
    val_std = results[model_name]['val_scores_std']
    
    ax4.plot(train_sizes, train_mean, 'o-', color='b', label='Training Score', linewidth=2)
    ax4.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                     alpha=0.2, color='b')
    ax4.plot(train_sizes, val_mean, 'o-', color='r', label='Validation Score', linewidth=2)
    ax4.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                     alpha=0.2, color='r')
    
    ax4.set_xlabel('Training Size', fontweight='bold', fontsize=11)
    ax4.set_ylabel('Score', fontweight='bold', fontsize=11)
    ax4.set_title('Learning Curve', fontweight='bold', fontsize=12)
    ax4.legend(loc='lower right', fontsize=10)
    ax4.grid(alpha=0.3)
    
    plt.tight_layout()
    filename = f'{idx+2:02d}_{model_name.replace(" ", "_").replace("(", "").replace(")", "")}_performance.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: {filename}")
    plt.close()

# ==========================================
# 7. MODEL COMPARISON SUMMARY GRAPHS
# ==========================================
print("\n📊 CREATING MODEL COMPARISON VISUALIZATIONS...")

# 7.1 Model Accuracy Comparison
print("  📈 Generating accuracy comparison...")
fig, ax = plt.subplots(figsize=(12, 8))
model_names_list = list(results.keys())
accuracies = [results[m]['accuracy'] for m in model_names_list]
colors_comp = plt.cm.viridis(np.linspace(0, 1, len(model_names_list)))
bars = ax.barh(range(len(model_names_list)), accuracies, color=colors_comp, alpha=0.8, edgecolor='black')

ax.set_yticks(range(len(model_names_list)))
ax.set_yticklabels(model_names_list, fontsize=11)
ax.set_xlabel('Accuracy', fontweight='bold', fontsize=12)
ax.set_title('Model Accuracy Comparison', fontweight='bold', fontsize=16)
ax.set_xlim([0.80, 1.0])
ax.grid(axis='x', alpha=0.3)

for i, (bar, acc) in enumerate(zip(bars, accuracies)):
    ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
           f'{acc:.4f}', ha='left', va='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{len(model_names_list)+3:02d}_model_comparison.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: {len(model_names_list)+3:02d}_model_comparison.png")
plt.close()

# 7.2 All ROC Curves Combined
print("  📈 Generating combined ROC curves...")
fig, ax = plt.subplots(figsize=(12, 10))
for model_name in results.keys():
    fpr, tpr, _ = roc_curve(y_test, results[model_name]['y_pred_proba'])
    roc_auc = results[model_name]['roc_auc']
    ax.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc:.3f})", linewidth=2.5, alpha=0.8)

ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=2)
ax.set_xlabel('False Positive Rate', fontweight='bold', fontsize=12)
ax.set_ylabel('True Positive Rate', fontweight='bold', fontsize=12)
ax.set_title('ROC Curves - All Models Comparison', fontweight='bold', fontsize=16)
ax.legend(loc='lower right', fontsize=11)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f'{len(model_names_list)+4:02d}_all_roc_curves.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: {len(model_names_list)+4:02d}_all_roc_curves.png")
plt.close()

print("\n✅ All individual visualizations created successfully!")
print(f"   Total graphs generated: {len(model_names_list) + 4}")

# ==========================================
# 6. RESULTS SUMMARY
# ==========================================
print("\n" + "="*80)
print("📋 FINAL RESULTS SUMMARY")
print("="*80)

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
print(f"   ROC AUC: {results_df.iloc[0]['ROC AUC']:.4f}")

# ==========================================
# 7. SAVE MODELS AND RESULTS
# ==========================================
print("\n💾 SAVING MODELS AND RESULTS...")

# Identify the best model
best_model_name = max(results.keys(), key=lambda x: results[x]['accuracy'])

# Save the best model
best_model = results[best_model_name]['model']
joblib.dump(best_model, 'best_model_advanced.pkl')
joblib.dump(sc, 'scaler_advanced.pkl')
print(f"✓ Saved best model: {best_model_name}")
print("✓ Saved scaler")

# Save all model results for the dashboard
model_data = {
    'model_names': list(results.keys()),
    'results': {
        name: {
            'accuracy': results[name]['accuracy'],
            'precision': results[name]['precision'],
            'recall': results[name]['recall'],
            'f1': results[name]['f1'],
            'roc_auc': results[name]['roc_auc'],
            'cv_mean': results[name]['cv_mean'],
            'confusion_matrix': results[name]['confusion_matrix'].tolist()
        }
        for name in results.keys()
    },
    'feature_names': feature_cols,
    'best_model': best_model_name
}

import json
with open('model_results.json', 'w') as f:
    json.dump(model_data, f, indent=2)
print("✓ Saved: model_results.json")

# Save results summary
results_df.to_csv('advanced_model_results.csv', index=False)
print("✓ Saved: advanced_model_results.csv")

print("\n" + "="*80)
print("✅ ADVANCED ANALYSIS COMPLETE!")
print("="*80)
print("\nGenerated Files:")
print("\n📊 Data Exploration:")
print("  - 01_value_counts.png")
print("  - 02_purchased_countplot.png")
print("\n🤖 Individual Model Reports:")
best_model_name = max(results.keys(), key=lambda x: results[x]['accuracy'])
for idx, model_name in enumerate(results.keys(), start=1):
    filename = f"{idx+2:02d}_{model_name.replace(' ', '_').replace('(', '').replace(')', '')}_performance.png"
    marker = " 🏆" if model_name == best_model_name else ""
    print(f"  - {filename}{marker}")
print("\n📈 Model Comparisons:")
print(f"  - {len(results)+3:02d}_model_comparison.png")
print(f"  - {len(results)+4:02d}_all_roc_curves.png")
print("\n💾 Saved Models:")
print("  - best_model_advanced.pkl")
print("  - scaler_advanced.pkl")
print("  - model_results.json")
print("  - advanced_model_results.csv")
print(f"\n🎯 Total visualizations: {len(results) + 4} graphs")
print("🎯 Ready for interactive dashboard!")
