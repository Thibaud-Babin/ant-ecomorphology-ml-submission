"""Print tables from outputs/lean/*.csv (whatever has finished)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # parent folder holds the shared modules
import pandas as pd
from pathlib import Path
L = Path(__file__).resolve().parent / "outputs" / "lean"
pd.set_option("display.width", 200)


def load(prefix):
    fs = sorted(L.glob(f"{prefix}*.csv"))
    return pd.concat([pd.read_csv(f).assign(step=f.stem) for f in fs]) if fs else None


def table(df, rows, metric="fold_auc"):
    t = df.groupby(rows + ["scheme", "task"])[metric].mean().unstack("task")
    t["mean"] = t.mean(axis=1)
    return t.round(3)


for title, prefix, rows in [("Exp 1: main comparison", "e1_", ["model", "features"]),
                            ("Exp 2a: size correction", "e2_size", ["variant"]),
                            ("Exp 2b: imputation", "e2_imp", ["variant"]),
                            ("Exp 2c: 110 species, 9 vs 20 traits", "e2_tri", ["model", "features"]),
                            ("Exp 4: tree axes", "e4_", ["morph", "k", "mode"])]:
    df = load(prefix)
    if df is None:
        continue
    for m in ("fold_auc", "macro_f1"):
        print(f"\n=== {title} | {m} ===")
        print(table(df, rows, m))

ecc, br = load("e2_ecc"), load("e2_size_ratio")
if ecc is not None and br is not None:
    print("\n=== Exp 2d: ensemble of classifier chains vs binary relevance (ratio) ===")
    both = pd.concat([ecc.assign(variant="ecc"), br.assign(variant="binary_relevance")])
    for m in ("fold_auc", "macro_f1"):
        print(m); print(table(both, ["variant"], m))
