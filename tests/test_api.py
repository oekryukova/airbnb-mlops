import numpy as np


def test_predict_matches_pipeline(client, trained_pipeline):
    pipeline, X, _ = trained_pipeline
    X_valid = X.dropna().head(5)
    records = X_valid.to_dict(orient="records")

    response = client.post("/predict", json={"records": records})

    assert response.status_code == 200
    api_preds = np.array(response.json()["predictions"])
    local_preds = pipeline.predict(X_valid)
    np.testing.assert_allclose(api_preds, local_preds, rtol=1e-6, atol=1e-6)
