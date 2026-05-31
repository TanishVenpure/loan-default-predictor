import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

def load_data(path):
    return pd.read_csv(path)

def preprocess_data(df):
    df.drop('LoanID', axis=1, inplace=True)
    categorical_cols = [
        'Education',
        'EmploymentType',
        'MaritalStatus',
        'HasMortgage',
        'HasDependents',
        'LoanPurpose',
        'HasCoSigner'
    ]
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    return df

def split_data(df):

    X = df.drop('Default', axis=1)
    y = df['Default']

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Apply SMOTE ONLY on training data
    smote = SMOTE(random_state=42)

    X_train, y_train = smote.fit_resample(
        X_train,
        y_train
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test