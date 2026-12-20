import numpy as np
import pandas as pd
import pytest

from train import build_pipeline, prepare_data


@pytest.fixture
def sample_df():
    n = 20
    df = pd.DataFrame(
        {
            "listing_id": list(range(1, n + 2)),
            "snapshot_date": ["2025-01-01"] * (n + 1),
            "latitude": [51.43 + i * 0.005 for i in range(n)] + [51.50],
            "longitude": [-0.16 + i * 0.005 for i in range(n)] + [-0.10],
            "accommodates": [2, 4, 2, 3, 6] * 4 + [2],
            "bathrooms": [1.0, np.nan, 1.5, 2.0, 1.0] * 4 + [1.0],
            "bedrooms": [1.0, 2.0, 1.0, 2.0, 3.0] * 4 + [1.0],
            "beds": [1.0, 2.0, 1.0, 2.0, 3.0] * 4 + [1.0],
            "minimum_nights": [1.0, 2.0, 3.0, 1.0, 2.0] * 4 + [1.0],
            "neighbourhood_cleansed": ["Wandsworth", "Camden", "Westminster", "Hackney"] * 5
            + ["Camden"],
            "property_type": ["Entire serviced apartment", "Entire rental unit"] * 10
            + ["Entire rental unit"],
            "room_type": ["Entire home/apt", "Private room"] * 10 + ["Entire home/apt"],
            "price": [90.0 + i * 10.0 for i in range(n)] + [10000.0],
        }
    )
    return df


@pytest.fixture
def trained_pipeline(sample_df):
    X, y, num_cols, cat_cols = prepare_data(sample_df)
    model = build_pipeline(num_cols, cat_cols, iterations=10, learning_rate=0.1, depth=3)
    model.fit(X, y, regressor__cat_features=cat_cols)
    return model, X, y, num_cols, cat_cols