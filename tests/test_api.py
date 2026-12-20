import pickle

from fastapi.testclient import TestClient

import api


def test_predict_endpoint_returns_price(trained_pipeline, tmp_path, monkeypatch):
    model, _, _, _, _ = trained_pipeline
    model_file = tmp_path / "model.pkl"
    with open(model_file, "wb") as f:
        pickle.dump(model, f)

    monkeypatch.setattr(api, "MODEL_PATH", model_file)

    payload = {
        "latitude": 51.43411,
        "longitude": -0.16102,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 1.0,
        "neighbourhood_cleansed": "Wandsworth",
        "property_type": "Entire serviced apartment",
        "room_type": "Entire home/apt",
    }

    with TestClient(api.app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert "price" in body
    assert isinstance(body["price"], float)
    assert body["price"] > 0


def test_predict_endpoint_rejects_invalid_payload(trained_pipeline, tmp_path, monkeypatch):
    model, _, _, _, _ = trained_pipeline
    model_file = tmp_path / "model.pkl"
    with open(model_file, "wb") as f:
        pickle.dump(model, f)

    monkeypatch.setattr(api, "MODEL_PATH", model_file)

    with TestClient(api.app) as client:
        response = client.post("/predict", json={"accommodates": 2})

    assert response.status_code == 422