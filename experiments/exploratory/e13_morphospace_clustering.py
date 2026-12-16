"""Exp 13 (lec 10, unsupervised): PCA + k-means / GMM on morphology only (no labels).
Do morphological clusters align with ecology or with ancestry?
Agreement measured with adjusted mutual information (AMI) between cluster assignment and
 - genus, and 20 tree clades (ancestry)
 - each ecological label (binary) -> mean AMI per task (ecology)
Null: same AMI with species shuffled (100x)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # parent folder holds the shared modules
from common import *
from common import _data
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_mutual_info_score as ami
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from phylo_axes import D_ALL
GENUS = _data()["genus"]
Xm = make_dataset("diet", "ratio")[0]
Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(Xm))
pca = PCA().fit(Z)
print("explained variance:", pca.explained_variance_ratio_.round(3))
print(pd.DataFrame(pca.components_[:3].T, index=Xm.columns, columns=["PC1", "PC2", "PC3"]).round(2))
PCs = pca.transform(Z)[:, :5]
clade = pd.Series(fcluster(linkage(squareform(D_ALL.to_numpy(), checks=False), "average"), 20, "maxclust"), index=D_ALL.index)
ref = {"genus": GENUS.loc[Xm.index].to_numpy(), "clade20": clade.loc[Xm.index].to_numpy()}
labels = {t: make_targets(t) if False else make_dataset(t, "ratio")[1] for t in TASKS}
rng = np.random.default_rng(0); rows = []
for method in ("kmeans", "gmm"):
    for k in (4, 8, 12):
        c = (KMeans(k, n_init=20, random_state=0).fit_predict(PCs) if method == "kmeans"
             else GaussianMixture(k, n_init=5, random_state=0).fit_predict(PCs))
        cs = pd.Series(c, index=Xm.index)
        def score(cs):
            r = {n: ami(v, cs.to_numpy()) for n, v in ref.items()}
            for t, Y in labels.items():
                cc = cs.loc[Y.index].to_numpy()
                r[t] = np.mean([ami(Y[col].to_numpy(), cc) for col in Y.columns])
            return r
        obs = score(cs)
        null = pd.DataFrame([score(pd.Series(rng.permutation(c), index=Xm.index)) for _ in range(100)])
        for n in obs:
            rows.append(dict(method=method, k=k, target=n, ami=obs[n], null_mean=null[n].mean(),
                             p=(1 + (null[n] >= obs[n]).sum()) / 101))
res = pd.DataFrame(rows); res.to_csv(OUT / "exp13_cluster.csv", index=False)
pd.set_option("display.width", 200)
print(res.pivot_table(index=["method", "k"], columns="target", values="ami").round(3).to_string())
print("\np-values (100 shuffles)\n", res.pivot_table(index=["method", "k"], columns="target", values="p").round(3).to_string())
# per-label enrichment for kmeans k=8: which ecological labels concentrate in which morphological clusters
c8 = pd.Series(KMeans(8, n_init=20, random_state=0).fit_predict(PCs), index=Xm.index)
print("\nk-means k=8: label share per cluster (rows=cluster)")
for t in ("nesting", "diet", "foraging"):
    Y = labels[t]; print(t); print(Y.groupby(c8.loc[Y.index]).mean().round(2).assign(n=Y.groupby(c8.loc[Y.index]).size()).to_string())
# figure: PC1-PC2 coloured by subterranean nesting (UND) and by leaf litter (LIT)
Y = labels["nesting"]; P = pd.DataFrame(PCs[:, :2], index=Xm.index, columns=["PC1", "PC2"]).loc[Y.index]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
for a, col in zip(ax, ["UND", "LIT", "CAN"]):
    a.scatter(P.PC1, P.PC2, c="lightgrey", s=12); s = Y[col] == 1
    a.scatter(P.PC1[s], P.PC2[s], s=14, label=col); a.set_title(f"Morphospace, nesting = {col}"); a.set_xlabel("PC1"); a.set_ylabel("PC2")
fig.tight_layout(); fig.savefig(OUT / "exp13_morphospace_nesting.png", dpi=150)
print("figure saved")
