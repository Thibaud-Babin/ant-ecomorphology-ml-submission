"""Exp 14: comparison of alternative preprocessing choices. Logreg (C=1, balanced), genus CV,
3 seeds, fold-averaged macro AUC. Each part is saved to outputs/exp14_<part>.csv as soon as it finishes.

 A  size correction: ratio (ours) vs GM (Mosimann log-shape ratios) vs GM + log size
 B  tree axes: PCoA on all species (src/prepare.py) vs fitted on training species (ours),
    x per-axis standardisation vs block scaling (PhylogenyAwareScaler), k = 20 / 25
 C  habitat regrouped: forest / open / anthropogenic; forest vs non-forest; generalist (>= 3 habitats)
 D  110 species: 9 vs 20 traits, with train-only tree axes and the morphology-beyond-relatives test
Usage: python e14_reconcile.py [A B C D]"""
import sys
from common import *
from common import _data
from phylo_axes import pcoa_fit_project, all_tips_axes, D_ALL
from e06_model_selection import auc_cols
from e05_morph_beyond_relatives import rel_features, GENUS
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

LR = lambda: OneVsRestClassifier(LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))


def fit_predict(Ftr, Fte, ytr, block_cols=0):
    """median impute -> scale -> logreg. The last `block_cols` columns (tree axes) are scaled as one
    block (divided by the std of the first axis) instead of one by one."""
    imp = SimpleImputer(strategy="median").fit(Ftr)
    A, B = imp.transform(Ftr), imp.transform(Fte)
    nm = A.shape[1] - block_cols
    if nm:
        sc = StandardScaler().fit(A[:, :nm]); A[:, :nm] = sc.transform(A[:, :nm]); B[:, :nm] = sc.transform(B[:, :nm])
    if block_cols:
        mu = A[:, nm:].mean(0); s = A[:, nm].std() or 1.0
        A[:, nm:] = (A[:, nm:] - mu) / s; B[:, nm:] = (B[:, nm:] - mu) / s
    return LR().fit(A, ytr).predict_proba(B)


def evaluate(Y, morph=None, tree=None, k=25, block=False, rel=False):
    """morph: DataFrame or None. tree: None | 'all' | 'train'. rel: add relatives' labels feature."""
    sp = Y.index; y = Y.to_numpy(); D = D_ALL.loc[sp, sp].to_numpy(); D2 = D ** 2
    g = GENUS.loc[sp].to_numpy(); out = []
    for seed in SEEDS:
        aucs = []
        for tr, te in get_cv(pd.DataFrame(index=sp), "genus", seed):
            parts_tr, parts_te = [], []
            if morph is not None:
                parts_tr.append(morph.loc[sp].to_numpy()[tr]); parts_te.append(morph.loc[sp].to_numpy()[te])
            if rel:
                parts_tr.append(rel_features(D, y, tr, tr, g, True)); parts_te.append(rel_features(D, y, te, tr, g, False))
            nb = 0
            if tree == "all":
                A = all_tips_axes(sp, k).to_numpy(); parts_tr.append(A[tr]); parts_te.append(A[te]); nb = k
            elif tree == "train":
                a, b = pcoa_fit_project(D2[np.ix_(tr, tr)], D2[np.ix_(te, tr)], k); parts_tr.append(a); parts_te.append(b); nb = k
            P = fit_predict(np.hstack(parts_tr), np.hstack(parts_te), y[tr], nb if block else 0)
            aucs.append(auc_cols(y[te], P))
        out.append(np.nanmean(aucs))
    return float(np.mean(out)), float(np.std(out))


def save(part, rows):
    """Save the rows of one part to CSV and print them as a task table."""
    df = pd.DataFrame(rows); df.to_csv(OUT / f"exp14_{part}.csv", index=False)
    pd.set_option("display.width", 220)
    idx = [c for c in df.columns if c not in ("task", "auc", "sd")]
    t = df.pivot_table(index=idx, columns="task", values="auc", sort=False)
    t["mean"] = t.mean(1); print(f"\n=== {part} ===\n{t.round(3).to_string()}", flush=True)


def part_A():
    """A: size correction, Weber ratios vs geometric-mean ratios (with or without log size)."""
    rows = []
    for task in TASKS:
        Y = make_dataset(task, "ratio")[1]
        ratio = make_features("ratio"); gm = make_features("GM")
        variants = {"ratio": ratio, "GM": gm, "GM + log size": gm.join(ratio[["log_size"]])}
        for name, X in variants.items():
            for tree in (None, "train"):
                m, s = evaluate(Y, X, tree)
                rows.append(dict(size_correction=name, tree_axes="25 train-only" if tree else "none", task=task, auc=m, sd=s))
    save("A_size", rows)


def part_B():
    """B: tree axes, all-species vs train-only PCoA, per-axis vs block scaling, 20 vs 25 axes."""
    rows = []
    for task in TASKS:
        Y = make_dataset(task, "ratio")[1]; X = make_features("ratio")
        for k in (20, 25):
            for mode in ("all", "train"):
                for block in (False, True):
                    for morph in (False, True):
                        m, s = evaluate(Y, X if morph else None, mode, k, block)
                        rows.append(dict(k=k, pcoa="all species" if mode == "all" else "train only",
                                         scaling="block" if block else "per axis",
                                         features="morph + tree" if morph else "tree only", task=task, auc=m, sd=s))
    save("B_tree_axes", rows)


HAB_GROUPS = {"forest": ["RF", "TDF", "TF", "BF"], "open": ["GR", "SH", "DE", "TU", "CO", "RZ"], "anthropogenic": ["UA", "AA"]}


def part_C():
    """C: alternative habitat targets (3 broad groups, forest vs not, generalists)."""
    H = make_targets("habitat")
    G = pd.DataFrame({k: H[[c for c in v if c in H]].max(1) for k, v in HAB_GROUPS.items()})
    targets = {"3 groups (forest/open/anthro)": G,
               "forest vs not": G[["forest"]].assign(not_forest=1 - G.forest),
               "generalist (>=3 habitats)": (H.sum(1) >= 3).astype(int).to_frame("generalist").assign(spec=lambda d: 1 - d.generalist)}
    X = make_features("ratio"); rows = []
    print("prevalence:", {k: v.mean().round(2).to_dict() for k, v in targets.items()})
    for name, Y in targets.items():
        Y = Y.loc[Y.index.intersection(X.index)]
        for feats, kw in (("morph", dict(morph=X)), ("tree (25 train-only)", dict(tree="train")),
                          ("morph + tree", dict(morph=X, tree="train")), ("relatives", dict(rel=True)),
                          ("morph + relatives", dict(morph=X, rel=True))):
            m, s = evaluate(Y, **kw)
            rows.append(dict(features=feats, task=name, auc=m, sd=s))
    save("C_habitat_groups", rows)


def part_D():
    """D: the 110-species subset, 9 vs 20 measurements, alone or with relatedness."""
    rows = []
    for task in TASKS:
        Y = make_dataset(task, "tri_ratio")[1]; Y = Y.loc[:, Y.sum() >= 5]
        X9 = make_features("ratio").loc[Y.index]; X20 = make_features("tri_ratio").loc[Y.index]
        for feats, kw in (("9 traits", dict(morph=X9)), ("20 traits", dict(morph=X20)),
                          ("tree (25 train-only)", dict(tree="train")), ("9 traits + tree", dict(morph=X9, tree="train")),
                          ("20 traits + tree", dict(morph=X20, tree="train")), ("relatives", dict(rel=True)),
                          ("9 traits + relatives", dict(morph=X9, rel=True)), ("20 traits + relatives", dict(morph=X20, rel=True))):
            m, s = evaluate(Y, **kw)
            rows.append(dict(features=feats, task=task, auc=m, sd=s))
    save("D_110_species", rows)


if __name__ == "__main__":
    from prepare import make_features, make_targets
    parts = sys.argv[1:] or ["A", "B", "C", "D"]
    start_log(f"exp14_{''.join(parts)}.log")
    for p in parts:
        globals()[f"part_{p}"]()
