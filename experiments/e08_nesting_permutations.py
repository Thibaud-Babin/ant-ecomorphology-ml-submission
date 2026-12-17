"""Nesting: 200 within-clade permutations of morphology (10/20/40 clades), seeds 0-2, genus CV, morph+relatives."""
import time
from e05_morph_beyond_relatives import *
start_log("exp8.log")
Z = linkage(squareform(D_ALL.to_numpy(), checks=False), "average")
rng = np.random.default_rng(1); t0 = time.time(); rows = []
obs = {s: run("nesting", "genus", s, "both") for s in SEEDS}
rel = {s: run("nesting", "genus", s, "rel") for s in SEEDS}
print("observed", obs, "relatives only", rel, flush=True)
for nc in (10, 20, 40):
    clade = pd.Series(fcluster(Z, nc, "maxclust"), index=D_ALL.index)
    for b in range(200 if nc == 20 else 60):
        Xp = permuted_morph(clade, rng)
        s = b % 3
        rows.append(dict(nc=nc, b=b, seed=s, auc=run("nesting", "genus", s, "both", Xp), obs=obs[s]))
    p = pd.DataFrame([r for r in rows if r["nc"] == nc])
    print(f"{nc} clades: null mean {p.auc.mean():.3f} sd {p.auc.std():.3f} | obs mean {np.mean(list(obs.values())):.3f} | "
          f"p = {(1 + (p.auc >= p.obs).sum()) / (1 + len(p)):.4f}  ({time.time()-t0:.0f}s)", flush=True)
pd.DataFrame(rows).to_csv(OUT / "exp8_perm.csv", index=False)
