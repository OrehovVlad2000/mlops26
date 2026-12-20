import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

load_dotenv()

S3_BUCKET = os.getenv("S3_BUCKET", "mlops26-course-bucket")
S3_KEY = os.getenv("S3_KEY", "prepared/train.csv")
S3_ENDPOINT = os.getenv("S3_ENDPOINT", "https://storage.yandexcloud.net")
S3_REGION = os.getenv("S3_REGION", "ru-central1")
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.pkl"))

TARGET = "price"
DROP_COLS = ["listing_id", "snapshot_date"]


def read_s3_csv(bucket, key):
    s3 = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=os.getenv("access_key"),
        aws_secret_access_key=os.getenv("secret_key"),
        region_name=S3_REGION,
    )
    response = s3.get_object(Bucket=bucket, Key=key)
    with response["Body"] as body:
        return pd.read_csv(body)


def prepare_data(df):
    price_limit = df[TARGET].quantile(0.99)
    df = df[df[TARGET] <= price_limit]
    print(f"Граница цены (99-й процентиль): {price_limit:.2f}")
    print(f"Строк после удаления выбросов: {len(df)}")

    X = df.drop(columns=[TARGET] + DROP_COLS)
    y = df[TARGET]

    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    return X, y, num_cols, cat_cols


def build_pipeline(num_cols, cat_cols, iterations=1000, learning_rate=0.05, depth=6):
    preprocess = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", "passthrough", cat_cols),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    regressor = TransformedTargetRegressor(
        regressor=CatBoostRegressor(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            random_seed=42,
            verbose=200,
        ),
        func=np.log1p,
        inverse_func=np.expm1,
    )

    return Pipeline([
        ("preprocess", preprocess),
        ("regressor", regressor),
    ])


def main():
    df = read_s3_csv(S3_BUCKET, S3_KEY)
    print(f"Прочитано s3://{S3_BUCKET}/{S3_KEY}: {df.shape}")

    X, y, num_cols, cat_cols = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    model = build_pipeline(num_cols, cat_cols)
    model.fit(X_train, y_train, regressor__cat_features=cat_cols)

    y_pred = model.predict(X_test)
    print(f"MAE:  {mean_absolute_error(y_test, y_pred):.3f}")
    print(f"RMSE: {root_mean_squared_error(y_test, y_pred):.3f}")
    print(f"R2:   {r2_score(y_test, y_pred):.3f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"Pipeline сохранён: {MODEL_PATH}")


if __name__ == "__main__":
    main()