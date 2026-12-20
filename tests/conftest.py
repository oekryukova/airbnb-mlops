import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api
import ml_utils


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "small_listings.csv"


@pytest.fixture
def mini_df() -> pd.DataFrame:
    return pd.read_csv(FIXTURE_PATH, dtype={"id": str})


class FakeS3Client:
    def __init__(self, payload: bytes):
        self.payload = payload
        self.calls = []

    def get_object(self, Bucket, Key):
        self.calls.append((Bucket, Key))
        return {"Body": io.BytesIO(self.payload)}


@pytest.fixture
def mini_csv_bytes(mini_df) -> bytes:
    return mini_df.to_csv(index=False).encode("utf-8")


@pytest.fixture
def fake_s3_client(mini_csv_bytes) -> FakeS3Client:
    return FakeS3Client(mini_csv_bytes)


@pytest.fixture
def trained_pipeline(mini_df):
    X, y = ml_utils.prepare_data(mini_df)
    preprocessor = ml_utils.build_preprocessor(X)
    pipeline = ml_utils.build_ridge_pipeline(preprocessor, alpha=1.0)
    pipeline.fit(X, y)
    return pipeline, X, y


@pytest.fixture
def client(trained_pipeline):
    pipeline, _, _ = trained_pipeline
    api.set_model(pipeline)
    with TestClient(api.app) as c:
        yield c
    api.clear_model()
