import os
import pandas as pd
from src.data_preprocessing import load_data, clean_data, preprocess_features
from src.eda import run_eda
from src.train import train_and_evaluate

def main():
    print("====================================================")
    print("       Customer Churn Prediction Pipeline           ")
    print("====================================================\n")
    
    # Paths
    raw_data_path = "customer churn data.csv"
    cleaned_data_path = "cleaned_customer_churn_data.csv"
    plots_dir = "plots"
    
    # 1. Load Data
    print(f"Step 1: Loading raw data from '{raw_data_path}'...")
    if not os.path.exists(raw_data_path):
        print(f"Error: File '{raw_data_path}' not found in current directory.")
        return
    df_raw = load_data(raw_data_path)
    print(f"Raw data shape: {df_raw.shape}\n")
    
    # 2. Clean Data
    print("Step 2: Cleaning data and fixing anomalies...")
    df_clean = clean_data(df_raw)
    print(f"Cleaned data shape: {df_clean.shape}")
    print(f"Saving cleaned dataset to '{cleaned_data_path}'...")
    df_clean.to_csv(cleaned_data_path, index=False)
    print("Cleaned data successfully saved.\n")
    
    # Display some comparisons of dirty vs cleaned values to verify
    print("Verify specific data cleaning details:")
    for customer_id in ['C006', 'C007', 'C008', 'C012', 'C014', 'C015', 'C016', 'C021']:
        raw_row = df_raw[df_raw['CustomerID'] == customer_id]
        clean_row = df_clean[df_clean['CustomerID'] == customer_id]
        if not raw_row.empty and not clean_row.empty:
            print(f"Customer {customer_id}:")
            # Show original and cleaned columns that changed
            for col in df_raw.columns:
                orig_val = raw_row[col].values[0]
                clean_val = clean_row[col].values[0]
                # Compare as strings to catch float comparison nuances
                if str(orig_val).strip() != str(clean_val).strip() and not (pd.isna(orig_val) and pd.isna(clean_val)):
                    print(f"  * {col}: '{orig_val}' -> '{clean_val}'")
    print()
    
    # 3. Exploratory Data Analysis (EDA)
    print("Step 3: Running Exploratory Data Analysis (EDA)...")
    run_eda(df_clean, output_dir=plots_dir)
    print("EDA completed.\n")
    
    # 4. Feature Preparation
    print("Step 4: Preprocessing features for Model Training...")
    X, y = preprocess_features(df_clean)
    print(f"Feature matrix shape: {X.shape}, Target shape: {y.shape}")
    print(f"Encoded features: {list(X.columns)}\n")
    
    # 5. Train & Evaluate Models
    print("Step 5: Training and evaluating models...")
    metrics, lr_coefs, dt_importances = train_and_evaluate(X, y, plots_dir=plots_dir)
    
    print("\n====================================================")
    print("               Final Model Comparison               ")
    print("====================================================")
    comparison_df = pd.DataFrame(metrics).T
    print(comparison_df[['Accuracy', 'Precision', 'Recall', 'F1-score']])
    
    print("\n--- Logistic Regression Feature Coefficients ---")
    print(lr_coefs.head(5).to_string(index=False))
    
    print("\n--- Decision Tree Feature Importances ---")
    print(dt_importances.head(5).to_string(index=False))
    print("====================================================\n")
    print("Pipeline completed successfully!")

if __name__ == "__main__":
    main()
