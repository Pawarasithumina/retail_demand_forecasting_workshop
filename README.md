# Retail demand forecasting (NIBM workshop)

Forecast daily sales for one store and one item, built as a small modular pipeline.

## How to run
Open the folder that **directly contains** `main.py` in PyCharm (File > Open). If you only see another folder with the same name inside, open that inner one. Then use PyCharm's Terminal tab:

```
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python main.py
```
Check: `dir` (Mac/Linux `ls`) must list `main.py` and `requirements.txt`, and `python -c "import sys; print(sys.prefix)"` must end with this project's `venv` folder.

## Pipeline
1. `src/data_preprocessing.py`  read and clean `data/raw/sales.csv`
2. `src/feature_engineering.py` calendar features and train/test split
3. `src/train_model.py`         random forest
4. `src/evaluate_model.py`      MAE, MSE, R2
5. `src/run_inference_future_predict.py` predict `data/inference/future_data.csv`

## Tests
```
pytest
```
