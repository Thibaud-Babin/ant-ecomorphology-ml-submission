"""Replicate Sosiak & Barden 2021 RF on their own specimen data, with stricter validation.

Output: outputs/sosiak_replication.csv (accuracy and balanced accuracy per target and protocol).
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_predict
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from common import start_log

start_log("sosiak_replication.log")

F = Path(__file__).resolve().parents[1] / "FESosiakSA1.xlsx"
df = pd.read_excel(F, sheet_name="all data (raw measurements)")
df["genus"] = df.species.str.split("_").str[0]
feats = df.columns[3:25].tolist()
print("specimens", len(df), "| species", df.species.nunique(), "| genera", df.genus.nunique(),
      "| subfamilies", df.subfamily.nunique())
print("specimens per species:", df.species.value_counts().value_counts().sort_index().to_dict())
m = df[feats].isna().sum(); print("missing values:", int(m.sum()), "of", df[feats].size, "|", m[m > 0].to_dict()); print("rows with any missing:", int(df[feats].isna().any(axis=1).sum()))
# are labels constant within species?
for t in ["ecomorph", "func_role", "nest_niche", "forag_niche"]:
    print(t, "| classes:", df[t].nunique(), "| species with >1 label:", int((df.groupby("species")[t].nunique() > 1).sum()),
          "| largest class share:", round(df[t].value_counts(normalize=True).iloc[0], 3))

X = df[feats].fillna(df[feats].median())
rows = []
for t in ["func_role", "nest_niche", "forag_niche", "ecomorph"]:
    y = df[t].astype(str).to_numpy()
    rf = RandomForestClassifier(500, random_state=0, n_jobs=2, oob_score=True).fit(X, y)
    r = dict(target=t, majority=df[t].value_counts(normalize=True).iloc[0], oob_specimen=rf.oob_score_)
    for name, cv, g in [("random_specimen_cv", StratifiedKFold(5, shuffle=True, random_state=0), None),
                        ("species_held_out", GroupKFold(5), df.species),
                        ("genus_held_out", GroupKFold(5), df.genus),
                        ("subfamily_held_out", GroupKFold(min(5, df.subfamily.nunique())), df.subfamily)]:
        p = cross_val_predict(RandomForestClassifier(500, random_state=0, n_jobs=2), X, y, cv=cv, groups=g)
        r[name] = accuracy_score(y, p)
        r[name + "_bal"] = balanced_accuracy_score(y, p)
    rows.append(r)
res = pd.DataFrame(rows).set_index("target").round(3)
res.to_csv(Path(__file__).resolve().parent / "outputs" / "sosiak_replication.csv")
pd.set_option("display.width", 250)
print(res[["majority", "oob_specimen", "random_specimen_cv", "species_held_out", "genus_held_out", "subfamily_held_out"]].to_string())
print("\nbalanced accuracy (chance = 1/#classes):")
print(res[[c for c in res.columns if c.endswith("_bal")]].to_string())
