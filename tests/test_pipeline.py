import pickle

import numpy as np


def test_pipeline_preprocess_fills_missing_with_train_median(trained_pipeline):
    model, X, _, num_cols, cat_cols = trained_pipeline
    preprocess = model.named_steps["preprocess"]

    sample_with_nan = X.iloc[:2].copy()
    sample_with_nan.loc[sample_with_nan.index[0], "bathrooms"] = np.nan

    transformed = preprocess.transform(sample_with_nan)

    assert transformed[num_cols].isna().sum().sum() == 0
    expected_median = X["bathrooms"].median()
    assert transformed.loc[sample_with_nan.index[0], "bathrooms"] == expected_median
    assert list(transformed[cat_cols].columns) == cat_cols


def test_pipeline_predictions_shape_and_values(trained_pipeline):
    model, X, _, _, _ = trained_pipeline

    preds = model.predict(X)

    assert len(preds) == len(X)
    assert np.isfinite(preds).all()
    assert (preds > 0).all()


def test_pipeline_save_and_load_predictions_match(trained_pipeline, tmp_path):
    model, X, _, _, _ = trained_pipeline
    preds_before = model.predict(X)

    model_file = tmp_path / "model.pkl"
    with open(model_file, "wb") as f:
        pickle.dump(model, f)

    with open(model_file, "rb") as f:
        loaded_model = pickle.load(f)

    preds_after = loaded_model.predict(X)
    assert np.allclose(preds_before, preds_after)