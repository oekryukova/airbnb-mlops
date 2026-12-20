import numpy as np
import pandas as pd

import ml_utils


def test_read_s3_csv_returns_dataframe(fake_s3_client):
    df = ml_utils.read_s3_csv(fake_s3_client, bucket="test-bucket", key="test-key.csv")

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 200
    assert "price" in df.columns
    assert "listing_id" in df.columns
    assert df["price"].dtype.kind in "fi"
    assert fake_s3_client.calls == [("test-bucket", "test-key.csv")]


def test_prepare_data_drops_missing_price(mini_df):
    df = mini_df.copy()
    df.loc[0, "price"] = np.nan

    X, y = ml_utils.prepare_data(df)

    assert len(X) == len(mini_df) - 1
    assert len(y) == len(X)
    assert 0 not in X.index


def test_prepare_data_excludes_target_and_ids(mini_df):
    X, y = ml_utils.prepare_data(mini_df)

    assert "price" not in X.columns
    assert "listing_id" not in X.columns
    assert "id" not in X.columns
    assert len(X) == len(y) == len(mini_df)


def test_prepare_data_target_values(mini_df):
    X, y = ml_utils.prepare_data(mini_df)

    assert y.name == "price"
    assert list(y) == list(mini_df["price"])
