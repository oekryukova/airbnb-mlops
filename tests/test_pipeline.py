import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer


def test_imputer_fit_on_train_only():
    train = pd.DataFrame({"alcohol": [10.0, np.nan, 14.0, 16.0]})
    new_data = pd.DataFrame({"alcohol": [100.0, np.nan]})
    imputer = SimpleImputer(strategy="median")
    imputer.fit(train)

    result = imputer.transform(new_data)

    np.testing.assert_allclose(result.ravel(), [100.0, 14.0])
    np.testing.assert_allclose(imputer.statistics_, [14.0])


def test_predictions_with_missing_value(trained_pipeline):
    pipeline, X, y = trained_pipeline
    sample = X.iloc[:3].copy()
    sample.iloc[0, 0] = np.nan

    predictions = pipeline.predict(sample)

    assert predictions.shape == (3,)
    assert np.isfinite(predictions).all()
