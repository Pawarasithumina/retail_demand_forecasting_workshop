import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Step 2a: calendar features."""
    df = df.copy()
    df["day_of_week"] = df["date"].dt.day_of_week
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    return df


def prepare_features(df: pd.DataFrame, target="sales_qty", test_size=0.2, random_state=42):
    """Step 2b: encode ids and split into train and test."""
    y = df[target]
    X = df.drop(columns=[target, "date"])

    store_le = LabelEncoder()
    X["store_id"] = store_le.fit_transform(X["store_id"])
    item_le = LabelEncoder()
    X["item_id"] = item_le.fit_transform(X["item_id"])

    os.makedirs("models", exist_ok=True)
    joblib.dump(store_le, "models/store_le.pkl")
    joblib.dump(item_le, "models/item_le.pkl")

    return train_test_split(X, y, test_size=test_size, random_state=random_state)
