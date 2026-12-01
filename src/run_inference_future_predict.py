import os
import joblib
import pandas as pd
from src.feature_engineering import add_features
from src.config.config import INFERENCE_OUTPUT_PATH


def run_inference_future_predict(model_path: str, input_path: str, output_path: str = INFERENCE_OUTPUT_PATH):
    """Step 5: predict a future file using the SAME features and encoders as training.

    1. load the future file   2. add the same features   3. encode ids with the saved encoders
    4. load the model         5. predict                 6. save
    """
    df = pd.read_csv(input_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna()
    df = add_features(df)

    store_le_path, item_le_path = "models/store_le.pkl", "models/item_le.pkl"
    if not (os.path.exists(store_le_path) and os.path.exists(item_le_path)):
        raise FileNotFoundError("Label encoders not found. Train first so store_le.pkl and item_le.pkl exist.")
    df["store_id"] = joblib.load(store_le_path).transform(df["store_id"])
    df["item_id"] = joblib.load(item_le_path).transform(df["item_id"])

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    model = joblib.load(model_path)

    X = df.drop(columns=[c for c in ("date", "sales_qty") if c in df.columns])
    df["sales_qty_pred"] = model.predict(X)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df
