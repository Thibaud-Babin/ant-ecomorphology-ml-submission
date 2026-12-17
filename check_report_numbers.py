"""Check the numbers quoted in the report against the saved experiment outputs.

Every value below is recomputed from the CSV files in ``experiments/outputs/`` (or from a log
line where a script only prints its result) and compared with the value written in
``report/report.tex``, at the precision used in the report. It needs no dataset and runs in a
few seconds:

    python check_report_numbers.py              # table of claims, PASS / DIFF
    python check_report_numbers.py --markdown   # the same table as Markdown (docs/claims.md)

If the lab dataset is present (``data/mor_eco.RData``), its size and SHA-256 are also checked.
To regenerate the outputs themselves, see the reproduction table in README.md.
"""
import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
O = ROOT / "experiments" / "outputs"
DATA = ROOT / "data" / "mor_eco.RData"
DATA_SIZE = 50_747
DATA_SHA256 = "69eb978d2b1fb9bb27876b1dfcec4021cb2a48fb5d9daf39823d68f5d65ab6e9"


# ---------------------------------------------------------------- readers
def auc_by_task(path):
    """Mean test AUC per task over folds and seeds (one ``experiments/outputs/exp6*/`` file)."""
    return pd.read_csv(O / path).groupby("task").auc.mean()


def nn5_genus():
    """5-nearest-relatives AUC per task, genus folds (printed by e06b; diet foraging habitat nesting mean)."""
    line = next(l for l in (O / "logs" / "results_e06b.log").read_text().splitlines()
                if l.startswith("nn5:tree"))
    v = [float(x) for x in line.split()[1:]]
    return dict(diet=v[0], foraging=v[1], habitat=v[2], nesting=v[3], mean=v[4])


def exp5_genus():
    """AUC per (feature set, task) for the relatives experiment, genus folds."""
    d = pd.read_csv(O / "exp5.csv")
    return d[d.scheme == "genus"].groupby(["which", "task"]).auc.mean()


def perm_p(null, task="nesting"):
    """Permutation p-value of e05 (morphology shuffled within ``null``), as computed by the script."""
    p = pd.read_csv(O / "exp5_perm.csv")
    e5 = pd.read_csv(O / "exp5.csv")
    obs = e5[(e5.scheme == "genus") & (e5.seed == 0) & (e5.which == "both")].set_index("task").auc[task]
    v = p[(p.null == null) & (p.task == task)].auc
    return (1 + (v >= obs).sum()) / (1 + len(v))


def clade_perm_p(nc):
    """Permutation p-value of e08 (nesting, morphology shuffled within ``nc`` clades)."""
    p = pd.read_csv(O / "exp8_perm.csv")
    g = p[p.nc == nc]
    return (1 + (g.auc >= g.obs).sum()) / (1 + len(g))


def distance(task, model, lo, path="exp18_distance.csv"):
    """AUC in one distance bin of the distance-to-nearest-relative analysis (e18)."""
    d = pd.read_csv(O / path)
    return d[(d.task == task) & (d.model == model) & (d.lo.round(1) == lo)].auc.iloc[0]


def trait_share(task, tree, trait):
    """Share of the 20 genus subsets in which ``trait`` is among the last three kept (e10)."""
    s = pd.read_csv(O / "exp10_stability.csv")
    s = s[(s.task == task) & (s.tree == tree)]
    return ((s.trait == trait) & (s["rank"] >= 7)).sum() / s.b.nunique()


def size_log(prefix):
    """Mean AUC of one size correction, morphology only (log of e20 / src.evaluate)."""
    for line in (O / "logs" / "size_corrections_src_check.log").read_text().splitlines():
        if line.startswith(prefix):
            return float(re.search(r"mean ([0-9.]+)", line).group(1))
    raise KeyError(name)


def tree_axes(pcoa, scaling, k=25):
    """Mean AUC of morphology + tree for one way of building the tree axes (e14 part B)."""
    b = pd.read_csv(O / "exp14_B_tree_axes.csv")
    return b[(b.k == k) & (b.pcoa == pcoa) & (b.scaling.str.startswith(scaling))
             & (b.features == "morph + tree")].auc.mean()


def csv_value(path, query, col):
    """One cell of a small summary CSV, selected with a pandas query."""
    return pd.read_csv(O / path).query(query)[col].iloc[0]


main = {k: auc_by_task(f"exp6/logreg_{k}.csv") for k in ("m", "t25", "mt25")}
models = {m: auc_by_task(f"exp6/{m}_mt25.csv") for m in
          ("logreg", "svm_rbf", "l1logreg", "xgb", "mlp", "rf", "knn")}
f1 = pd.read_csv(O / "exp6/logreg_mt25.csv").groupby("task")[["f1_tuned", "f1_floor"]].mean()
e5 = exp5_genus()
nn5 = nn5_genus()
infl = pd.read_csv(O / "exp19_inflation.csv").set_index("features").inflation
holm = pd.read_csv(O / "exp19_holm.csv", index_col=0)
oc = pd.read_csv(O / "exp15_open_closed.csv")
e16 = pd.read_csv(O / "e16_nested_elimination_auc_summary.csv").delta
sos = pd.read_csv(O / "sosiak_replication.csv", index_col=0)
d110 = pd.read_csv(O / "exp14_D_110_species.csv")

# (report section, claim, value in report, recomputed value, decimals in report, source)
CLAIMS = [
    ("Table I", "Morphology, diet", 0.655, main["m"]["diet"], 3, "e06 -> exp6/logreg_m.csv"),
    ("Table I", "Morphology, foraging", 0.643, main["m"]["foraging"], 3, "e06 -> exp6/logreg_m.csv"),
    ("Table I", "Morphology, nesting", 0.640, main["m"]["nesting"], 3, "e06 -> exp6/logreg_m.csv"),
    ("Table I", "Morphology, habitat", 0.513, main["m"]["habitat"], 3, "e06 -> exp6/logreg_m.csv"),
    ("Table I", "Morphology, mean", 0.613, main["m"].mean(), 3, "e06 -> exp6/logreg_m.csv"),
    ("Table I", "Tree, diet", 0.726, main["t25"]["diet"], 3, "e06 -> exp6/logreg_t25.csv"),
    ("Table I", "Tree, foraging", 0.715, main["t25"]["foraging"], 3, "e06 -> exp6/logreg_t25.csv"),
    ("Table I", "Tree, nesting", 0.530, main["t25"]["nesting"], 3, "e06 -> exp6/logreg_t25.csv"),
    ("Table I", "Tree, habitat", 0.523, main["t25"]["habitat"], 3, "e06 -> exp6/logreg_t25.csv"),
    ("Table I", "Tree, mean", 0.624, main["t25"].mean(), 3, "e06 -> exp6/logreg_t25.csv"),
    ("Table I", "Morphology + tree, diet", 0.748, main["mt25"]["diet"], 3, "e06 -> exp6/logreg_mt25.csv"),
    ("Table I", "Morphology + tree, foraging", 0.742, main["mt25"]["foraging"], 3, "e06 -> exp6/logreg_mt25.csv"),
    ("Table I", "Morphology + tree, nesting", 0.597, main["mt25"]["nesting"], 3, "e06 -> exp6/logreg_mt25.csv"),
    ("Table I", "Morphology + tree, habitat", 0.522, main["mt25"]["habitat"], 3, "e06 -> exp6/logreg_mt25.csv"),
    ("Table I", "Morphology + tree, mean (headline)", 0.652, main["mt25"].mean(), 3, "e06 -> exp6/logreg_mt25.csv"),
    ("Table I", "5 nearest relatives, diet", 0.715, nn5["diet"], 3, "e06b -> logs/results_e06b.log"),
    ("Table I", "5 nearest relatives, foraging", 0.701, nn5["foraging"], 3, "e06b -> logs/results_e06b.log"),
    ("Table I", "5 nearest relatives, nesting", 0.533, nn5["nesting"], 3, "e06b -> logs/results_e06b.log"),
    ("Table I", "5 nearest relatives, habitat", 0.541, nn5["habitat"], 3, "e06b -> logs/results_e06b.log"),
    ("Table I", "5 nearest relatives, mean", 0.623, nn5["mean"], 3, "e06b -> logs/results_e06b.log"),
    ("Results", "Morphology added to relatives, nesting gain", 0.10, e5["both", "nesting"] - e5["rel", "nesting"], 2, "e05 -> exp5.csv"),
    ("Results", "Morphology added to relatives, diet gain", 0.01, e5["both", "diet"] - e5["rel", "diet"], 2, "e05 -> exp5.csv"),
    ("Results", "Morphology added to relatives, foraging gain", 0.01, e5["both", "foraging"] - e5["rel", "foraging"], 2, "e05 -> exp5.csv"),
    ("Results", "Nesting gain, p (20 clades, 200 permutations)", 0.005, clade_perm_p(20), 3, "e08 -> exp8_perm.csv"),
    ("Results", "Nesting gain, p (10 clades)", 0.016, clade_perm_p(10), 3, "e08 -> exp8_perm.csv"),
    ("Results", "Nesting gain, p (40 clades)", 0.016, clade_perm_p(40), 3, "e08 -> exp8_perm.csv"),
    ("Results", "Nesting gain, p after Holm", 0.025, holm.loc["nesting", "p_holm"], 3, "e19 -> exp19_holm.csv"),
    ("Results", "Nesting gain, p with morphology shuffled within genera", 0.29, perm_p("genus"), 2, "e05 -> exp5_perm.csv"),
    ("Results", "Closed vs open: morphology", 0.639, csv_value("exp15_open_closed.csv", "version=='strict' and features=='morph'", "auc"), 3, "e15 -> exp15_open_closed.csv"),
    ("Results", "Closed vs open: nearest relatives", 0.525, csv_value("exp15_open_closed.csv", "version=='strict' and features=='relatives'", "auc"), 3, "e15 -> exp15_open_closed.csv"),
    ("Results", "Closed vs open: gain over relatedness", 0.11, csv_value("exp17_openclosed_summary.csv", "nc==20", "gain"), 2, "e17 -> exp17_openclosed_summary.csv"),
    ("Results", "Closed vs open: p (20 clades)", 0.07, csv_value("exp17_openclosed_summary.csv", "nc==20", "p"), 2, "e17 -> exp17_openclosed_summary.csv"),
    ("Results", "Closed vs open: p after Holm", 0.28, holm.loc["open vs closed", "p_holm"], 2, "e19 -> exp19_holm.csv"),
    ("Results", "Macro-F1 diet, morphology + tree", 0.57, f1.loc["diet", "f1_tuned"], 2, "e06 -> exp6/logreg_mt25.csv"),
    ("Results", "Macro-F1 diet, all-labels baseline", 0.46, f1.loc["diet", "f1_floor"], 2, "e06 -> exp6/logreg_mt25.csv"),
    ("Results", "Macro-F1 foraging, morphology + tree", 0.55, f1.loc["foraging", "f1_tuned"], 2, "e06 -> exp6/logreg_mt25.csv"),
    ("Results", "Macro-F1 foraging, all-labels baseline", 0.32, f1.loc["foraging", "f1_floor"], 2, "e06 -> exp6/logreg_mt25.csv"),
    ("Results", "Macro-F1 nesting, morphology + tree", 0.48, f1.loc["nesting", "f1_tuned"], 2, "e06 -> exp6/logreg_mt25.csv"),
    ("Results", "Macro-F1 habitat, morphology + tree", 0.36, f1.loc["habitat", "f1_tuned"], 2, "e06 -> exp6/logreg_mt25.csv"),
    ("Results", "Random-fold inflation, morphology", 0.06, infl["Morphology"], 2, "e19 -> exp19_inflation.csv"),
    ("Results", "Random-fold inflation, tree", 0.13, infl["Tree (25 axes)"], 2, "e19 -> exp19_inflation.csv"),
    ("Results", "Random-fold inflation, morphology + tree", 0.11, infl.filter(like="+").iloc[0], 2, "e19 -> exp19_inflation.csv"),
    ("Results", "Random-fold inflation, nearest relatives", 0.13, infl.filter(like="relatives").iloc[0], 2, "e19 -> exp19_inflation.csv"),
    ("Distance", "Nesting, tree, below 20 Myr", 0.69, distance("nesting", "logreg tree", 0), 2, "e18 -> exp18_distance.csv"),
    ("Distance", "Nesting, tree, 70-100 Myr", 0.47, distance("nesting", "logreg tree", 70), 2, "e18 -> exp18_distance.csv"),
    ("Distance", "Nesting, morphology, lowest bin", 0.60, pd.read_csv(O / "exp18_distance.csv").query("task=='nesting' and model=='logreg morph'").auc.min(), 2, "e18 -> exp18_distance.csv"),
    ("Distance", "Nesting, morphology, highest bin", 0.69, pd.read_csv(O / "exp18_distance.csv").query("task=='nesting' and model=='logreg morph'").auc.max(), 2, "e18 -> exp18_distance.csv"),
    ("Distance", "Diet, tree, below 20 Myr", 0.79, distance("diet", "logreg tree", 0), 2, "e18 -> exp18_distance.csv"),
    ("Distance", "Diet, morphology, below 20 Myr", 0.67, distance("diet", "logreg morph", 0), 2, "e18 -> exp18_distance.csv"),
    ("Distance", "Genus folds, nesting, farthest third: morphology", 0.63, distance("nesting", "logreg morph", 92.2, "exp18_distance_genus_only.csv"), 2, "e18 -> exp18_distance_genus_only.csv"),
    ("Distance", "Genus folds, nesting, farthest third: tree", 0.43, distance("nesting", "logreg tree", 92.2, "exp18_distance_genus_only.csv"), 2, "e18 -> exp18_distance_genus_only.csv"),
    ("Traits", "Eye length in last three, diet, no tree", 1.00, trait_share("diet", False, "Eye_L_EL_rel"), 2, "e10 -> exp10_stability.csv"),
    ("Traits", "Eye length in last three, foraging, no tree", 1.00, trait_share("foraging", False, "Eye_L_EL_rel"), 2, "e10 -> exp10_stability.csv"),
    ("Traits", "Mandible length, diet, no tree", 0.75, trait_share("diet", False, "Mand_L_H_MLF_rel"), 2, "e10 -> exp10_stability.csv"),
    ("Traits", "Mandible length, nesting, no tree", 0.75, trait_share("nesting", False, "Mand_L_H_MLF_rel"), 2, "e10 -> exp10_stability.csv"),
    ("Traits", "Eye length, diet, with tree", 0.10, trait_share("diet", True, "Eye_L_EL_rel"), 2, "e10 -> exp10_stability.csv"),
    ("Traits", "Body size, nesting, with tree", 0.80, trait_share("nesting", True, "log_size"), 2, "e10 -> exp10_stability.csv"),
    ("Traits", "Pronotum width, diet, with tree", 0.70, trait_share("diet", True, "Pronotal_W_PW_rel"), 2, "e10 -> exp10_stability.csv"),
    ("Traits", "Femur length, diet, with tree", 0.55, trait_share("diet", True, "Meta_Femur_L_ML_rel"), 2, "e10 -> exp10_stability.csv"),
    ("Traits", "Head width, foraging, with tree", 0.85, trait_share("foraging", True, "Head_W_HW_rel"), 2, "e10 -> exp10_stability.csv"),
    ("Traits", "Femur length, foraging, with tree", 0.80, trait_share("foraging", True, "Meta_Femur_L_ML_rel"), 2, "e10 -> exp10_stability.csv"),
    ("Traits", "Nested elimination vs all 9 traits, smallest loss", -0.005, e16.max(), 3, "e16 -> e16_nested_elimination_auc_summary.csv"),
    ("Traits", "Nested elimination vs all 9 traits, largest loss", -0.055, e16.min(), 3, "e16 -> e16_nested_elimination_auc_summary.csv"),
    ("Methods", "Size correction: Weber ratios", 0.619, size_log("ratio {}"), 3, "e20 -> logs/size_corrections_src_check.log"),
    ("Methods", "Size correction: allometric residuals", 0.614, size_log("raw {'size_residuals': True}"), 3, "e20 -> logs/size_corrections_src_check.log"),
    ("Methods", "Size correction: geometric mean", 0.612, size_log("GM {}"), 3, "e20 -> logs/size_corrections_src_check.log"),
    ("Methods", "Size correction: raw log measurements", 0.608, size_log("raw {}"), 3, "e20 -> logs/size_corrections_src_check.log"),
    ("Methods", "Tree axes fitted on all species, per-axis scaling", 0.608, tree_axes("all species", "per axis"), 3, "e14 -> exp14_B_tree_axes.csv"),
    ("Methods", "Tree axes fitted on training species (used)", 0.652, tree_axes("train only", "per axis"), 3, "e14 -> exp14_B_tree_axes.csv"),
    ("Limits", "110 species: diet with 9 traits", 0.66, d110.query("features=='9 traits' and task=='diet'").auc.iloc[0], 2, "e14 -> exp14_D_110_species.csv"),
    ("Limits", "110 species: diet with 20 traits", 0.72, d110.query("features=='20 traits' and task=='diet'").auc.iloc[0], 2, "e14 -> exp14_D_110_species.csv"),
    ("Appendix", "Model table: SVM (RBF), mean", 0.648, models["svm_rbf"].mean(), 3, "e06 -> exp6/svm_rbf_mt25.csv"),
    ("Appendix", "Model table: logistic regression L1, mean", 0.647, models["l1logreg"].mean(), 3, "e06 -> exp6/l1logreg_mt25.csv"),
    ("Appendix", "Model table: XGBoost, mean", 0.641, models["xgb"].mean(), 3, "e06 -> exp6/xgb_mt25.csv"),
    ("Appendix", "Model table: MLP, mean", 0.640, models["mlp"].mean(), 3, "e06 -> exp6/mlp_mt25.csv"),
    ("Appendix", "Model table: random forest, mean", 0.632, models["rf"].mean(), 3, "e06 -> exp6/rf_mt25.csv"),
    ("Appendix", "Model table: kNN, mean", 0.631, models["knn"].mean(), 3, "e06 -> exp6/knn_mt25.csv"),
    ("Appendix", "XGBoost nesting, difference to logistic regression", -0.054, models["xgb"]["nesting"] - models["logreg"]["nesting"], 3, "e06 -> exp6/"),
]
for t, name in [("func_role", "Functional role"), ("nest_niche", "Nesting niche"),
                ("forag_niche", "Foraging niche"), ("ecomorph", "Ecomorph")]:
    for col, label in [("majority", "majority class"), ("oob_specimen", "OOB, species in"),
                       ("species_held_out", "species held out"), ("genus_held_out", "genera held out")]:
        CLAIMS.append(("Table II", f"Sosiak & Barden, {name}: {label}", None, sos.loc[t, col], 2,
                       "sosiak_replication -> sosiak_replication.csv"))


def report_table_ii():
    """Values of Table II as written in report/report.tex, in CLAIMS order."""
    tex = (ROOT / "report" / "report.tex").read_text(encoding="utf-8")
    block = tex[tex.index("\\label{tab:sosiak}"):]
    vals = []
    for name in ("Functional role", "Nesting niche", "Foraging niche", "Ecomorph"):
        row = re.search(re.escape(name) + r"\s*&([^\\]*)\\\\", block).group(1)
        vals += [float(x) for x in row.split("&")]
    return vals


def main_():
    rows, it = [], iter(report_table_ii())
    for sec, claim, rep, val, dec, src in CLAIMS:
        rep = next(it) if rep is None else rep
        ok = round(float(val), dec) == round(rep, dec)
        rows.append((sec, claim, f"{rep:.{dec}f}", f"{float(val):.{dec}f}", "PASS" if ok else "DIFF", src))
    md = "--markdown" in sys.argv
    if md:
        print("| Section | Claim | Report | Recomputed | Check | Script -> output |\n|---|---|---|---|---|---|")
        for r in rows:
            print("| " + " | ".join(r) + " |")
    else:
        for r in rows:
            print(f"{r[4]:4s}  {r[0]:9s} {r[1]:58s} report {r[2]:>7s}  outputs {r[3]:>7s}   ({r[5]})")
    n_bad = sum(r[4] != "PASS" for r in rows)
    if DATA.exists():
        b = DATA.read_bytes()
        same = len(b) == DATA_SIZE and hashlib.sha256(b).hexdigest() == DATA_SHA256
        data_msg = "dataset: data/mor_eco.RData matches the file used (size and SHA-256)" if same \
            else "dataset: data/mor_eco.RData DIFFERS from the file used for the report"
        n_bad += not same
    else:
        data_msg = "dataset: not present (unpublished, see README > Data availability); outputs checked only"
    if not md:
        print(f"\n{len(rows) - sum(r[4] != 'PASS' for r in rows)}/{len(rows)} report numbers match the outputs. {data_msg}")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main_()
