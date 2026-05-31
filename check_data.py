import pandas as pd

# Load dataset
df = pd.read_csv("data/loan_default.csv")

print("===== SHAPE =====")
print(df.shape)

print("\n===== COLUMNS =====")
print(df.columns)

print("\n===== DATA INFO =====")
print(df.info())

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== UNIQUE VALUES (Categorical Columns) =====")
for col in df.select_dtypes(include='object'):
    print(f"\nColumn: {col}")
    print(df[col].unique())