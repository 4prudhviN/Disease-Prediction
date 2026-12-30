import numpy as np

from model import build_model, load_dataset, predict_sample, train_and_evaluate


def test_dataset_has_expected_shape_and_labels():
    X, y, feature_names = load_dataset()
    assert X.shape == (569, 30)
    assert len(feature_names) == 30
    assert set(y.unique()) == {0, 1}


def test_model_trains_and_returns_metrics():
    result = train_and_evaluate("Random Forest")
    assert result.X_test.shape[0] > 0
    assert set(result.metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert all(0.0 <= value <= 1.0 for value in result.metrics.values())
    assert result.confusion.shape == (2, 2)


def test_prediction_returns_valid_class_and_probabilities():
    X, _, _ = load_dataset()
    model = build_model("Logistic Regression")
    model.fit(X, load_dataset()[1])
    output = predict_sample(model, X.iloc[0].to_dict())
    assert output["label"] in {"Benign", "Malignant"}
    assert np.isclose(
        output["benign_probability"] + output["malignant_probability"], 1.0
    )
