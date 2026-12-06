import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.pkl"))

NUM_COLS = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]

model = None


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@asynccontextmanager
async def lifespan(app):
    global model
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    print(f"Pipeline загружен: {MODEL_PATH}")
    yield


app = FastAPI(title="mlops26 API", lifespan=lifespan)


@app.post("/predict")
def predict(listing: Listing):
    df = pd.DataFrame([listing.model_dump()])
    df[NUM_COLS] = df[NUM_COLS].astype(float)
    price = model.predict(df)[0]
    return {"price": round(float(price), 2)}