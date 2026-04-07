import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_data(path):
    """Load CSV data from the given path."""
    df = pd.read_csv(path)
    return df

def preprocess(df):
    """
    Clean and encode the data so the ML model can understand it.
    - Drops missing rows
    - Converts text columns (like 'Month') to numbers
    - Splits into features (X) and target label (y)
    """
    df = df.dropna()

    le = LabelEncoder()
    df['Month'] = le.fit_transform(df['Month'])
    df['VisitorType'] = le.fit_transform(df['VisitorType'])
    df['Weekend'] = le.fit_transform(df['Weekend'].astype(str))
    df['Revenue'] = le.fit_transform(df['Revenue'].astype(str))

    X = df.drop('Revenue', axis=1)
    y = df['Revenue']

    return X, y
