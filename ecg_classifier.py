"""Classify ECG heartbeats (normal vs ventricular) on MIT-BIH records.

Pipeline: download annotated records from PhysioNet, extract a fixed
window around each annotated beat, build simple time-domain features and
train a class-weighted k-nearest-neighbours classifier (NumPy only).

Evaluation is **inter-patient**: the classifier is trained on some
records and tested on completely different records (different patients).
A random beat-level split would leak patient-specific morphology into
the test set and inflate the metrics, so it is deliberately not used.
"""
import json

import numpy as np
from scipy import signal

FS = 360
# Disjoint record sets: no patient appears in both train and test.
TRAIN_RECORDS = ["100", "106", "119", "200"]
TEST_RECORDS = ["208", "221", "228"]
WINDOW = int(0.6 * FS)  # 0.6 s around the R peak
LABEL_MAP = {"N": 0, "V": 1}  # normal vs premature ventricular contraction


def filter_ecg(ecg, fs=FS):
    """Low-pass 40 Hz + notch 50 Hz + high-pass 0.5 Hz cascade."""
    b, a = signal.butter(4, 40.0 / (fs / 2), btype="low")
    out = signal.filtfilt(b, a, ecg)
    b, a = signal.iirnotch(50.0 / (fs / 2), 30.0)
    out = signal.filtfilt(b, a, out)
    b, a = signal.butter(4, 0.5 / (fs / 2), btype="high")
    return signal.filtfilt(b, a, out)


def beat_features(window):
    """Time-domain features of one beat window."""
    return np.array([
        window.max(), window.min(), window.mean(), window.std(),
        np.ptp(window), np.argmax(window) / len(window),
        np.mean(np.abs(np.diff(window))),
        np.sqrt(np.mean(window ** 2)),
    ])


def load_record(name):
    """Return (X, y) beat features/labels for one MIT-BIH record."""
    import wfdb  # lazy: only needed for downloading, not for tests

    record, _ = wfdb.rdsamp(name, pn_dir="mitdb")
    ann = wfdb.rdann(name, "atr", pn_dir="mitdb")
    ecg = filter_ecg(record[:, 0])
    half = WINDOW // 2
    X, y = [], []
    for sample, symbol in zip(ann.sample, ann.symbol):
        if symbol not in LABEL_MAP:
            continue
        if sample - half < 0 or sample + half >= len(ecg):
            continue
        X.append(beat_features(ecg[sample - half:sample + half]))
        y.append(LABEL_MAP[symbol])
    return np.array(X), np.array(y)


def load_dataset(records):
    """Concatenate beats from several records; returns (X, y, groups).

    ``groups`` holds the record name of each beat, which makes it
    possible to verify that train/test patients never overlap.
    """
    Xs, ys, groups = [], [], []
    for name in records:
        X, y = load_record(name)
        Xs.append(X)
        ys.append(y)
        groups.extend([name] * len(y))
    return np.vstack(Xs), np.concatenate(ys), np.array(groups)


def knn_predict(X_train, y_train, X_test, k=5):
    """Class-weighted kNN: minority-class votes count more.

    Ventricular beats are ~5% of the data, so plain majority voting
    would almost never predict them. Each neighbour votes with weight
    inversely proportional to its class frequency in the training set.
    """
    counts = np.bincount(y_train, minlength=2).astype(float)
    class_weight = counts.sum() / (2.0 * np.maximum(counts, 1))
    preds = []
    for x in X_test:
        dist = np.linalg.norm(X_train - x, axis=1)
        neighbours = y_train[np.argsort(dist)[:k]]
        scores = np.bincount(
            neighbours, weights=class_weight[neighbours], minlength=2
        )
        preds.append(int(scores.argmax()))
    return np.array(preds)


def evaluate(y_true, y_pred):
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    ppv = tp / (tp + fp) if tp + fp else 0.0
    return {
        "accuracy": (tp + tn) / len(y_true),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "f1": 2 * ppv * sensitivity / (ppv + sensitivity)
        if ppv + sensitivity else 0.0,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def run(train_records=TRAIN_RECORDS, test_records=TEST_RECORDS, k=5):
    """Train on ``train_records``, test on unseen ``test_records``."""
    assert not set(train_records) & set(test_records), "patient leakage"
    X_train, y_train, _ = load_dataset(train_records)
    X_test, y_test, _ = load_dataset(test_records)
    mu, sigma = X_train.mean(0), X_train.std(0) + 1e-9
    pred = knn_predict(
        (X_train - mu) / sigma, y_train, (X_test - mu) / sigma, k=k
    )
    metrics = evaluate(y_test, pred)
    return {
        "train_records": train_records,
        "test_records": test_records,
        "train_beats": int(len(y_train)),
        "train_ventricular": int((y_train == 1).sum()),
        "test_beats": int(len(y_test)),
        "test_ventricular": int((y_test == 1).sum()),
        "k": k,
        **metrics,
    }


def save_confusion_matrix_svg(metrics, path="confusion_matrix.svg"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14)
    ax.set_xticks([0, 1], ["Normal", "Ventricular"])
    ax.set_yticks([0, 1], ["Normal", "Ventricular"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Inter-patient test (records "
                 + ", ".join(metrics["test_records"]) + ")")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    results = run()
    for key, value in results.items():
        print(f"{key}: {value}")
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    save_confusion_matrix_svg(results)
    print("Wrote results.json and confusion_matrix.svg")
    return results


if __name__ == "__main__":
    main()
