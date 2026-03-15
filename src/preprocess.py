# preprocess.py

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load_data(path):
    """
    Load dataset from CSV
    """
    df = pd.read_csv(path)
    return df


def clean_data(df):
    """
    Remove unnecessary columns
    """
    cols_to_drop = ["RowNumber", "CustomerId", "Surname"]
    df = df.drop(cols_to_drop, axis=1)
    return df


def encode_categorical(df):
    """
    Convert categorical columns into numeric
    """
    le = LabelEncoder()

    df["Gender"] = le.fit_transform(df["Gender"])
    df["Geography"] = le.fit_transform(df["Geography"])

    return df


def split_features_target(df):
    """
    Split dataset into X and y
    """
    X = df.drop("Exited", axis=1)
    y = df["Exited"]

    return X, y


def scale_features(X_train, X_test):
    """
    Standardize feature values
    """
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled