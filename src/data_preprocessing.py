import pandas as pd
import numpy as np

def load_data(filepath):
    """Loads the customer churn CSV data."""
    return pd.read_csv(filepath)

def clean_data(df):
    """
    Cleans the raw customer churn DataFrame by addressing missing values, 
    incorrect types, negative values, and outliers using context-aware rules.
    """
    df_clean = df.copy()
    
    # 1. Clean CustomerID (strip whitespace just in case)
    df_clean['CustomerID'] = df_clean['CustomerID'].astype(str).str.strip()
    
    # 2. Convert numeric columns to float/int, coercing invalid non-numeric strings (like "abc") to NaN
    df_clean['MonthlyCharges'] = pd.to_numeric(df_clean['MonthlyCharges'], errors='coerce')
    df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')
    df_clean['Tenure'] = pd.to_numeric(df_clean['Tenure'], errors='coerce')
    df_clean['LastLoginDays'] = pd.to_numeric(df_clean['LastLoginDays'], errors='coerce')
    df_clean['SupportTickets'] = pd.to_numeric(df_clean['SupportTickets'], errors='coerce')
    
    # 3. Handle negative values (e.g., C014 has Tenure = -5 and TotalCharges = -342.5)
    # We take the absolute value for Tenure and TotalCharges
    df_clean['Tenure'] = df_clean['Tenure'].abs()
    df_clean['TotalCharges'] = df_clean['TotalCharges'].abs()
    
    # 4. Correct extreme outliers (e.g., C021 has Tenure = 999 while MonthlyCharges = 85.5 and TotalCharges = 1200)
    # If Tenure is abnormally high (> 100 on a small dataset where maximum realistic is much less), 
    # and we have TotalCharges and MonthlyCharges, we recalculate Tenure.
    for idx, row in df_clean.iterrows():
        if row['Tenure'] > 100 and pd.notna(row['MonthlyCharges']) and pd.notna(row['TotalCharges']) and row['MonthlyCharges'] > 0:
            calculated_tenure = round(row['TotalCharges'] / row['MonthlyCharges'])
            df_clean.at[idx, 'Tenure'] = calculated_tenure

    # 5. Mathematically reconstruct missing numeric values where possible
    for idx, row in df_clean.iterrows():
        # Case 1: Tenure is missing, but TotalCharges and MonthlyCharges are available
        if pd.isna(row['Tenure']) and pd.notna(row['TotalCharges']) and pd.notna(row['MonthlyCharges']) and row['MonthlyCharges'] > 0:
            df_clean.at[idx, 'Tenure'] = round(row['TotalCharges'] / row['MonthlyCharges'])
            
        # Case 2: MonthlyCharges is missing, but TotalCharges and Tenure are available
        if pd.isna(row['MonthlyCharges']) and pd.notna(row['TotalCharges']) and pd.notna(row['Tenure']) and row['Tenure'] > 0:
            df_clean.at[idx, 'MonthlyCharges'] = round(row['TotalCharges'] / row['Tenure'], 2)
            
        # Case 3: TotalCharges is missing, but MonthlyCharges and Tenure are available
        if pd.isna(row['TotalCharges']) and pd.notna(row['MonthlyCharges']) and pd.notna(row['Tenure']):
            df_clean.at[idx, 'TotalCharges'] = round(row['MonthlyCharges'] * row['Tenure'], 2)

    # 6. Fill remaining missing numerical values with median
    numeric_cols = ['Tenure', 'MonthlyCharges', 'TotalCharges', 'LastLoginDays', 'SupportTickets']
    for col in numeric_cols:
        median_val = df_clean[col].median()
        df_clean[col] = df_clean[col].fillna(median_val)
        
    # 7. Fill missing categorical values with the mode of that column
    categorical_cols = ['Gender', 'Partner', 'Dependents', 'PhoneService', 'InternetService', 'Contract', 'PaymentMethod']
    for col in categorical_cols:
        # Strip whitespaces and handle empty/NaN strings
        df_clean[col] = df_clean[col].astype(str).str.strip()
        df_clean[col] = df_clean[col].replace({'nan': np.nan, '': np.nan})
        mode_val = df_clean[col].mode()[0] if not df_clean[col].mode().empty else "Unknown"
        df_clean[col] = df_clean[col].fillna(mode_val)
        
    # Clean the target variable Churn (strip and map to 0/1)
    df_clean['Churn'] = df_clean['Churn'].astype(str).str.strip()
    df_clean['Churn'] = df_clean['Churn'].map({'Yes': 1, 'No': 0})
    # If any NaNs remain in target, drop them (should not happen on this dataset)
    df_clean = df_clean.dropna(subset=['Churn'])
    df_clean['Churn'] = df_clean['Churn'].astype(int)

    return df_clean

def preprocess_features(df):
    """
    Applies encoding to categorical features and prepares feature matrix X and target y.
    """
    # Exclude CustomerID and Churn target
    feature_cols = [col for col in df.columns if col not in ['CustomerID', 'Churn']]
    
    # We will use one-hot encoding for categorical variables
    # Let's specify which columns are categorical
    cat_cols = ['Gender', 'Partner', 'Dependents', 'PhoneService', 'InternetService', 'Contract', 'PaymentMethod']
    num_cols = ['SeniorCitizen', 'Tenure', 'MonthlyCharges', 'TotalCharges', 'SupportTickets', 'LastLoginDays']
    
    # One-hot encode using pandas
    df_encoded = pd.get_dummies(df[feature_cols], columns=cat_cols, drop_first=True)
    
    # Ensure all boolean columns from get_dummies are converted to 0/1 integers for ML algorithms
    bool_cols = df_encoded.select_dtypes(include=['bool']).columns
    df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)
    
    X = df_encoded
    y = df['Churn']
    
    return X, y
