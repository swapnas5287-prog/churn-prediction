import os
import matplotlib.pyplot as plt
import seaborn as sns

def run_eda(df, output_dir="plots"):
    """
    Performs exploratory data analysis on the cleaned DataFrame and saves plots.
    """
    # Create the output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print(f"Starting EDA... Saving plots to: {output_dir}")
    
    # Set standard seaborn style for beautiful plots
    sns.set_theme(style="whitegrid")
    
    # 1. Churn Count Distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x='Churn', hue='Churn', palette="viridis", legend=False)
    plt.title("Distribution of Customer Churn")
    plt.xlabel("Churned (0 = No, 1 = Yes)")
    plt.ylabel("Customer Count")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "churn_distribution.png"), dpi=150)
    plt.close()
    
    # 2. Tenure distribution by Churn status
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x='Tenure', hue='Churn', multiple='stack', kde=True, palette="coolwarm", bins=10)
    plt.title("Tenure Distribution by Churn Status")
    plt.xlabel("Tenure (Months)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "tenure_by_churn.png"), dpi=150)
    plt.close()
    
    # 3. Monthly Charges by Churn status
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x='Churn', y='MonthlyCharges', hue='Churn', palette="Set2", legend=False)
    plt.title("Monthly Charges by Churn Status")
    plt.xlabel("Churned (0 = No, 1 = Yes)")
    plt.ylabel("Monthly Charges ($)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "monthly_charges_by_churn.png"), dpi=150)
    plt.close()

    # 4. Correlation Matrix of Numerical Features
    num_cols = ['SeniorCitizen', 'Tenure', 'MonthlyCharges', 'TotalCharges', 'SupportTickets', 'LastLoginDays', 'Churn']
    plt.figure(figsize=(8, 6))
    corr_matrix = df[num_cols].corr()
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title("Correlation Matrix of Numeric Features")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "correlation_matrix.png"), dpi=150)
    plt.close()
    
    # 5. Churn Rate by Contract Type
    plt.figure(figsize=(8, 5))
    contract_churn = df.groupby('Contract')['Churn'].mean().reset_index()
    sns.barplot(data=contract_churn, x='Contract', y='Churn', hue='Contract', palette="magma", legend=False)
    plt.title("Churn Rate by Contract Type")
    plt.xlabel("Contract Type")
    plt.ylabel("Churn Rate (Proportion)")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "churn_rate_by_contract.png"), dpi=150)
    plt.close()

    print("EDA completed. Generated plots:")
    print(" - plots/churn_distribution.png")
    print(" - plots/tenure_by_churn.png")
    print(" - plots/monthly_charges_by_churn.png")
    print(" - plots/correlation_matrix.png")
    print(" - plots/churn_rate_by_contract.png")
