import pandas as pd;
df = pd.read_csv(r'underwriter\ml_engine\data\loan_data.csv'); 
print(df['Loan_Status'].value_counts(dropna=False)); 
print('\nPercentages:\n', df['Loan_Status'].value_counts(normalize=True, dropna=False).mul(100).round(2))