import numpy as np
import pytest

from ecg_classifier import (
    TEST_RECORDS,
    TRAIN_RECORDS,
    beat_features,
    evaluate,
    knn_predict,
    run,
)


def test_beat_features_shape():
    assert beat_features(np.zeros(216)).shape == (8,)


def test_train_test_records_are_disjoint():
    # Inter-patient protocol: no record may appear on both sides.
    assert not set(TRAIN_RECORDS) & set(TEST_RECORDS)


def test_run_rejects_patient_leakage():
    with pytest.raises(AssertionError):
        run(train_records=["100"], test_records=["100"])


def test_evaluate_perfect():
    m = evaluate(np.array([0, 1, 1, 0]), np.array([0, 1, 1, 0]))
    assert m["accuracy"] == 1.0
    assert m["sensitivity"] == 1.0
    assert m["balanced_accuracy"] == 1.0


def test_evaluate_all_normal_prediction():
    # Predicting only the majority class must not look good.
    m = evaluate(np.array([0, 0, 1, 1]), np.array([0, 0, 0, 0]))
    assert m["accuracy"] == 0.5
    assert m["sensitivity"] == 0.0
    assert m["balanced_accuracy"] == 0.5


def test_knn_separates_clusters():
    X_train = np.array([[0.0], [0.1], [5.0], [5.1]])
    y_train = np.array([0, 0, 1, 1])
    assert knn_predict(
        X_train, y_train, np.array([[0.05], [5.05]]), k=1
    ).tolist() == [0, 1]
