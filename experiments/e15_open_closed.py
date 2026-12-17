"""Exp 15: habitat grouping suggested by the host lab. Closed = forests (RF, TDF, TF, BF); open = GR, SH, DE, TU.
Riparian (RZ), coastal (CO) and anthropised (UA, AA) are ignored. Logreg, genus CV, 3 seeds,
fold-averaged AUC. Two versions:
  both-labels  every species with >= 1 closed or open habitat; labels 'closed' and 'open' (can be both)
  strict       only species that are exclusively closed or exclusively open (binary)"""
from common import *
from e14_reconcile import evaluate
from prepare import make_targets, make_features

CLOSED, OPEN = ["RF", "TDF", "TF", "BF"], ["GR", "SH", "DE", "TU"]
H = make_targets("habitat"); X = make_features("ratio")
c = H[[h for h in CLOSED if h in H]].max(1); o = H[[h for h in OPEN if h in H]].max(1)
keep = (c + o > 0) & H.index.isin(X.index)
both = pd.DataFrame({"closed": c, "open": o})[keep]
strict = both[(both.closed + both.open) == 1]


def main():
    """Score morphology, tree, relatives and combinations on both open/closed targets and save the table."""
    rows = []
    for name, Y in (("both-labels", both), ("strict", strict)):
        print(f"{name}: n={len(Y)}, prevalence {Y.mean().round(2).to_dict()}", flush=True)
        for feats, kw in (("morph", dict(morph=X)), ("tree (25 train-only)", dict(tree="train")),
                          ("morph + tree", dict(morph=X, tree="train")), ("relatives", dict(rel=True)),
                          ("morph + relatives", dict(morph=X, rel=True))):
            m, s = evaluate(Y, **kw)
            rows.append(dict(version=name, features=feats, auc=round(m, 3), sd=round(s, 3)))
            print(f"  {feats:22s} {m:.3f} ± {s:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "exp15_open_closed.csv", index=False)


if __name__ == "__main__":
    start_log("exp15.log")
    main()
