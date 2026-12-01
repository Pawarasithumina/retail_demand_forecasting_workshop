"""Central place for paths and column names. Change a path here, nowhere else."""

DATA_RAW_PATH = "data/raw/sales.csv"
DATA_CLEAN_PATH = "data/processed/clean_sales.csv"
DATA_FEATURE_PATH = "data/processed/features.csv"

MODEL_PATH = "models/random_forest.pkl"

INFERENCE_INPUT_PATH = "data/inference/future_data.csv"
INFERENCE_OUTPUT_PATH = "outputs/predictions.csv"

TARGET_COL = "sales_qty"
FEATURE_COLS = ["store_id", "item_id", "day_of_week", "is_weekend"]
