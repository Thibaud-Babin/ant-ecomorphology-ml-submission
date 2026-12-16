"""Self-check for the fold-averaged AUC in src/evaluate.py (no pytest needed).

Run from the repository root: python tests/test_foldwise_auc.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluate import _foldwise  # noqa: E402


def main():
    # Two folds with different prevalence and different probability scales:
    # fold 0 ranks perfectly, fold 1 mostly. Pooling mixes the scales (0.875),
    # averaging inside folds keeps each ranking on its own scale (0.833).
    y = np.array([1, 0, 1, 0, 0, 0])
    p = np.array([0.9, 0.1, 0.2, 0.3, 0.15, 0.05])
    fold = np.array([0, 0, 1, 1, 1, 1])
    foldwise = _foldwise(roc_auc_score, y, p, fold)
    expected = np.mean([roc_auc_score(y[fold == 0], p[fold == 0]),
                        roc_auc_score(y[fold == 1], p[fold == 1])])
    assert np.isclose(foldwise, expected), (foldwise, expected)
    assert foldwise < roc_auc_score(y, p), (foldwise, roc_auc_score(y, p))

    # A constant dummy is at chance inside every fold.
    rng = np.random.default_rng(0)
    y2 = rng.integers(0, 2, 400)
    fold2 = np.repeat(np.arange(4), 100)
    assert np.isclose(_foldwise(roc_auc_score, y2, np.zeros(400), fold2), 0.5)

    # Folds where only one class is present cannot be scored and are skipped.
    y3 = np.array([1, 0, 0, 0, 0, 0, 0])
    p3 = np.array([0.9, 0.1, 0.2, 0.3, 0.15, 0.05, 0.01])
    fold3 = np.array([0, 0, 1, 1, 2, 2, 2])
    assert np.isclose(_foldwise(roc_auc_score, y3, p3, fold3),
                      roc_auc_score(y3[fold3 == 0], p3[fold3 == 0]))
    assert np.isnan(_foldwise(roc_auc_score, np.zeros(4), np.zeros(4), np.array([0, 0, 1, 1])))

    print("fold-averaged AUC checks passed")


if __name__ == "__main__":
    main()
