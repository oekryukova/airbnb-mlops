import pickle

import numpy as np


def test_saved_pipeline(trained_pipeline, tmp_path):
    pipeline, X, y = trained_pipeline
    path = tmp_path / "model.pkl"

    with open(path, "wb") as file:
        pickle.dump(pipeline, file)
    with open(path, "rb") as file:
        restored = pickle.load(file)

    assert path.is_file()
    np.testing.assert_array_equal(
        restored.predict(X), pipeline.predict(X),
    )
