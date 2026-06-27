import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import os

def train_and_evaluate(X, y, plots_dir="plots"):
    """
    Splits the data, trains Logistic Regression and Decision Tree models, 
    and evaluates their performance.
    """
    # 1. Split data (80% train, 20% test). Stratify to preserve class proportions.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    print(f"Dataset Split: Training samples = {len(X_train)}, Testing samples = {len(X_test)}")
    
    # 2. Scale the numerical features
    # Numerical features are columns that are not one-hot encoded (binary indicators)
    # But since all columns are numeric, we can scale the ones with higher variance (non-binary)
    # Or just scale all columns for simplicity (except target).
    # Scaler fits on train and transforms both train and test.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # ------------------
    # Logistic Regression
    # ------------------
    print("\n--- Training Logistic Regression ---")
    log_reg = LogisticRegression(C=1.0, random_state=42, max_iter=1000)
    log_reg.fit(X_train_scaled, y_train)
    
    y_pred_lr = log_reg.predict(X_test_scaled)
    lr_acc = accuracy_score(y_test, y_pred_lr)
    lr_prec = precision_score(y_test, y_pred_lr, zero_division=0)
    lr_rec = recall_score(y_test, y_pred_lr, zero_division=0)
    lr_f1 = f1_score(y_test, y_pred_lr, zero_division=0)
    lr_conf = confusion_matrix(y_test, y_pred_lr)
    
    print(f"Accuracy:  {lr_acc:.4f}")
    print(f"Precision: {lr_prec:.4f}")
    print(f"Recall:    {lr_rec:.4f}")
    print(f"F1-score:  {lr_f1:.4f}")
    print("Confusion Matrix:")
    print(lr_conf)

    # Calculate Coefficients for feature importance
    lr_coefs = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': log_reg.coef_[0]
    }).sort_values(by='Coefficient', key=abs, ascending=False)
    
    # ------------------
    # Decision Tree
    # ------------------
    print("\n--- Training Decision Tree ---")
    # Using low max_depth (e.g., 3) to prevent overfitting on this small dataset
    dt = DecisionTreeClassifier(max_depth=3, min_samples_split=2, random_state=42)
    dt.fit(X_train, y_train) # Decision trees do not require scaling
    
    y_pred_dt = dt.predict(X_test)
    dt_acc = accuracy_score(y_test, y_pred_dt)
    dt_prec = precision_score(y_test, y_pred_dt, zero_division=0)
    dt_rec = recall_score(y_test, y_pred_dt, zero_division=0)
    dt_f1 = f1_score(y_test, y_pred_dt, zero_division=0)
    dt_conf = confusion_matrix(y_test, y_pred_dt)
    
    print(f"Accuracy:  {dt_acc:.4f}")
    print(f"Precision: {dt_prec:.4f}")
    print(f"Recall:    {dt_rec:.4f}")
    print(f"F1-score:  {dt_f1:.4f}")
    print("Confusion Matrix:")
    print(dt_conf)
    
    # Feature Importances for Decision Tree
    dt_importances = pd.DataFrame({
        'Feature': X.columns,
        'Importance': dt.feature_importances_
    }).sort_values(by='Importance', ascending=False)

    # 3. Save Decision Tree Visualization
    plt.figure(figsize=(12, 8))
    plot_tree(
        dt, 
        feature_names=list(X.columns), 
        class_names=['No Churn', 'Churn'], 
        filled=True, 
        rounded=True, 
        fontsize=10
    )
    plt.title("Decision Tree Visualization for Churn Prediction")
    plt.tight_layout()
    dt_plot_path = os.path.join(plots_dir, "decision_tree.png")
    plt.savefig(dt_plot_path, dpi=150)
    plt.close()
    print(f"Decision tree visualization saved to: {dt_plot_path}")

    # Compile results
    metrics = {
        'Logistic Regression': {
            'Accuracy': lr_acc,
            'Precision': lr_prec,
            'Recall': lr_rec,
            'F1-score': lr_f1,
            'Confusion Matrix': lr_conf.tolist()
        },
        'Decision Tree': {
            'Accuracy': dt_acc,
            'Precision': dt_prec,
            'Recall': dt_rec,
            'F1-score': dt_f1,
            'Confusion Matrix': dt_conf.tolist()
        }
    }
    
    return metrics, lr_coefs, dt_importances
