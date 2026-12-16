"""Lean rerun of exp 1 (fold-averaged AUC), exp 2 (choices) and exp 4 (tree axes).
Logistic regression (+ cheap baselines) only. Each step is saved to outputs/lean/<step>.csv as soon
as it finishes and skipped if already there, so an interruption loses at most one step."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # parent folder holds the shared modules
import sys
from common import *
from common import _data, _proba
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import ClassifierChain
from sklearn.base import BaseEstimator, ClassifierMixin
from phylo_axes import run as run_axes

LEAN = OUT / "lean"; LEAN.mkdir(exist_ok=True)
LR = lambda: OneVsRestClassifier(LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))


class ECC(BaseEstimator, ClassifierMixin):
    """Ensemble of classifier chains with random label orders (Read et al. 2011)."""
    def __init__(self, n_chains=10):
        self.n_chains = n_chains
    def fit(self, X, Y):
        self.chains_ = [ClassifierChain(LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000),
                                        order="random", random_state=i).fit(X, Y)
                        for i in range(self.n_chains)]
        return self
    def predict_proba(self, X):
        return np.mean([c.predict_proba(X) for c in self.chains_], axis=0)


def step(name, fn):
    f = LEAN / f"{name}.csv"
    if f.exists():
        return pd.read_csv(f)
    df = fn(); df.to_csv(f, index=False)
    print("done", name, flush=True)
    return df


STEPS = {
    # exp 1: corrected metric for the main comparison
    "e1_prior": lambda: evaluate("prior", "ratio", lambda: make_pipeline(DummyClassifier(strategy="prior"))),
    "e1_nn1": lambda: evaluate("phylo_nn1", "tree", None, k=1),
    "e1_nn5": lambda: evaluate("phylo_nn5", "tree", None, k=5),
    "e1_lr_ratio": lambda: evaluate("logreg", "ratio", lambda: make_pipeline(LR())),
    "e1_lr_phylo": lambda: evaluate("logreg", "phylo", lambda: make_pipeline(LR())),
    "e1_lr_both": lambda: evaluate("logreg", "ratio+phylo", lambda: make_pipeline(LR())),
    # exp 2a: size correction
    "e2_size_raw": lambda: evaluate("logreg", "raw", lambda: make_pipeline(LR())).assign(variant="raw"),
    "e2_size_ratio": lambda: evaluate("logreg", "ratio", lambda: make_pipeline(LR())).assign(variant="ratio"),
    "e2_size_resid": lambda: evaluate("logreg", "raw", lambda: make_pipeline(LR(), size_residuals=True)).assign(variant="raw_residuals"),
    # exp 2b: imputation
    **{f"e2_imp_{i}": (lambda i=i: evaluate("logreg", "ratio", lambda: make_pipeline(LR(), impute=i)).assign(variant=i))
       for i in ("median", "knn", "iterative")},
    # exp 2d: classifier chains
    "e2_ecc": lambda: evaluate("ecc", "ratio", lambda: make_pipeline(ECC())).assign(variant="ecc"),
}


def tri_steps():
    sub = make_dataset("diet", "tri_ratio")[0].index
    out = {f"e2_tri_{f}": (lambda f=f: evaluate("logreg", f, lambda: make_pipeline(LR()), subset=sub))
           for f in ("ratio", "tri_ratio", "phylo", "ratio+phylo", "tri_ratio+phylo")}
    out["e2_tri_nn5"] = lambda: evaluate("phylo_nn5", "tree", None, subset=sub, k=5)
    return out


def axes_steps():
    out = {}
    for morph in (False, True):
        for k in (5, 10, 25, 50):
            for mode in ("all", "train_only"):
                def fn(morph=morph, k=k, mode=mode):
                    rows = [dict(morph=morph, k=k, mode=mode, task=t, scheme=s, seed=sd,
                                 **run_axes(t, k, mode, morph, lambda: make_pipeline(LR()), s, sd))
                            for t in TASKS for s in ("random", "genus") for sd in SEEDS]
                    return pd.DataFrame(rows)
                out[f"e4_{'mp' if morph else 'p'}_k{k}_{mode}"] = fn
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["e1", "e2", "e4"]
    allsteps = {**STEPS, **tri_steps(), **axes_steps()}
    for name, fn in allsteps.items():
        if name.split("_")[0] in which:
            step(name, fn)
    print("ALL DONE", flush=True)
