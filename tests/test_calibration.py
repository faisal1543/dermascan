"""DERM-17 / O5: temperature scaling and ECE (numpy only)."""
import numpy as np

from perception.calibration import expected_calibration_error, fit_temperature, nll, softmax


def overconfident(seed=0, n=3000, k=7, true_t=2.5):
    """Logits whose correct calibration temperature is true_t."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1.5, size=(n, k))
    p = softmax(base)
    labels = np.array([rng.choice(k, p=row) for row in p])
    return base * true_t, labels


def test_softmax_rows_sum_to_one_and_temperature_keeps_argmax():
    logits = np.array([[2.0, 1.0, 0.1], [0.0, 3.0, -1.0]])
    for t in (0.5, 1.0, 4.0):
        p = softmax(logits, t)
        assert np.allclose(p.sum(axis=1), 1)
        assert (p.argmax(axis=1) == logits.argmax(axis=1)).all()


def test_fit_temperature_recovers_known_value():
    logits, labels = overconfident()
    t = fit_temperature(logits, labels)
    assert 2.1 < t < 2.9
    assert nll(logits, labels, t) < nll(logits, labels, 1.0)


def test_scaling_reduces_ece_on_overconfident_logits():
    logits, labels = overconfident(seed=1)
    t = fit_temperature(logits, labels)
    assert expected_calibration_error(softmax(logits, t), labels) < expected_calibration_error(softmax(logits), labels)


def test_ece_is_zero_for_perfect_confident_predictions():
    probs = np.eye(4)[[0, 1, 2, 3, 0]]
    assert expected_calibration_error(probs, [0, 1, 2, 3, 0]) == 0.0
