
import os
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar-based features."""
    df = df.copy()
    df["day_of_week"] = df["date"].dt.day_of_week
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    return df


def prepare_features(df: pd.DataFrame, target="sales_qty", test_size=0.2):
    """Prepare features and split data chronologically."""

    # Ensure records are ordered by date
    df = df.sort_values("date").reset_index(drop=True)

    y = df[target]
    X = df.drop(columns=[target, "date"])

    # Encode categorical identifiers
    store_le = LabelEncoder()
    X["store_id"] = store_le.fit_transform(X["store_id"])

    item_le = LabelEncoder()
    X["item_id"] = item_le.fit_transform(X["item_id"])

    # Save encoders for future inference
    os.makedirs("models", exist_ok=True)
    joblib.dump(store_le, "models/store_le.pkl")
    joblib.dump(item_le, "models/item_le.pkl")

    # Chronological train/test split
    split_index = int(len(df) * (1 - test_size))

    if split_index <= 0 or split_index >= len(df):
        raise ValueError("Invalid test_size for the available dataset.")

    X_train = X.iloc[:split_index].copy()
    X_test = X.iloc[split_index:].copy()

    y_train = y.iloc[:split_index].copy()
    y_test = y.iloc[split_index:].copy()

    return X_train, X_test, y_train, y_test
