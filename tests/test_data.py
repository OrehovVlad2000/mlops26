import io

import pandas as pd

import train


def test_read_s3_csv_with_mock(monkeypatch, sample_df):
    csv_bytes = sample_df.to_csv(index=False).encode("utf-8")

    class FakeS3Client:
        def get_object(self, Bucket, Key):
            assert Bucket == "test-bucket"
            assert Key == "test/train.csv"
            return {"Body": io.BytesIO(csv_bytes)}

    monkeypatch.setattr(train.boto3, "client", lambda *args, **kwargs: FakeS3Client())

    df = train.read_s3_csv("test-bucket", "test/train.csv")

    assert isinstance(df, pd.DataFrame)
    assert df.shape == sample_df.shape
    assert list(df.columns) == list(sample_df.columns)


def test_prepare_data_removes_outliers_and_splits_columns(sample_df):
    X, y, num_cols, cat_cols = train.prepare_data(sample_df)

    assert len(X) == len(sample_df) - 1
    assert len(y) == len(X)
    assert y.max() < 10000.0
    assert "price" not in X.columns
    assert "listing_id" not in X.columns
    assert "snapshot_date" not in X.columns
    assert set(num_cols) == {
        "latitude",
        "longitude",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "minimum_nights",
    }
    assert set(cat_cols) == {
        "neighbourhood_cleansed",
        "property_type",
        "room_type",
    }