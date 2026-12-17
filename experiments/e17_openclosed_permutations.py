"""Exp 17: is the open-vs-closed habitat signal more than ancestry?
Same protocol as e08 (nesting), applied to the strict habitat target of e15:
232 species that are exclusively closed (forest) or exclusively open, genus CV, 3 seeds,
fold-averaged AUC. Null: morphology shuffled within tree clades (10 / 20 / 40 clades), so the
permuted morphology keeps the phylogenetic structure but loses its link with the habitat.
We compare morphology + relatives' labels against relatives' labels alone: the gain is the
part of the signal that ancestry alone does not explain.

The permutation results are checkpointed to outputs/exp17_openclosed_perm.csv every 100
permutations and reloaded on the next run, so an interrupted run resumes where it stopped."""
import time

from common import *
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from common import _data
from e14_reconcile import evaluate
from e15_open_closed import strict, X

D_ALL = _data()["phy_dist"]
N_PERM = {10: 200, 20: 1000, 40: 200}
CK = OUT / "exp17_openclosed_perm.csv"
start_log("e17.log", "a" if CK.exists() else "w")

Z = linkage(squareform(D_ALL.to_numpy(), checks=False), "average")
rng = np.random.default_rng(1)
t0 = time.time()


def save_checkpoint(frame):
    """Write via a temporary file so an interrupted write cannot truncate the checkpoint."""
    tmp = CK.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(CK)

obs, obs_sd = evaluate(strict, morph=X, rel=True)
rel, rel_sd = evaluate(strict, morph=None, rel=True)
morph, morph_sd = evaluate(strict, morph=X)
print(f"{len(strict)} species | morph+relatives {obs:.3f} | relatives only {rel:.3f} "
      f"| morph only {morph:.3f} | gain {obs - rel:+.3f}", flush=True)

loaded = pd.read_csv(CK) if CK.exists() else pd.DataFrame()
if len(loaded):
    missing = {"nc", "b", "auc"} - set(loaded.columns)
    if missing:
        raise ValueError(f"{CK} is missing columns {sorted(missing)}")
    loaded = loaded[["nc", "b", "auc"]].drop_duplicates(["nc", "b"], keep="last")
rows = loaded.to_dict("records")
done = {(int(r["nc"]), int(r["b"])) for r in rows}
if done:
    print(f"Resuming: {len(done)} permutations already in {CK.name}", flush=True)

for nc, n_perm in N_PERM.items():
    clade = pd.Series(fcluster(Z, nc, "maxclust"), index=D_ALL.index)
    for b in range(n_perm):
        # Always run the permutation (even when skipping a completed entry) so the
        # RNG stream advances identically to an uninterrupted run.
        Xp = X.loc[strict.index].copy()
        for _, idx in Xp.groupby(clade.loc[Xp.index]).groups.items():
            idx = list(idx)
            Xp.loc[idx] = X.loc[rng.permutation(idx)].to_numpy()
        if (nc, b) in done:
            continue
        rows.append(dict(nc=nc, b=b, auc=evaluate(strict, morph=Xp, rel=True)[0]))
        if (b + 1) % 100 == 0:
            save_checkpoint(pd.DataFrame(rows))
            print(f"  {nc} clades: {b + 1}/{n_perm} ({time.time() - t0:.0f}s)", flush=True)

perm = pd.DataFrame(rows)
perm["obs"] = obs
perm["rel"] = rel
perm["gain"] = perm.auc - rel
save_checkpoint(perm)

summary = []
for nc, p in perm.groupby("nc"):
    pv = (1 + (p.auc >= obs).sum()) / (1 + len(p))
    summary.append(dict(nc=nc, n_perm=len(p), obs=obs, rel=rel, gain=obs - rel,
                        null_mean=p.auc.mean(), null_sd=p.auc.std(), p=pv))
    print(f"\n{nc} clades: observed {obs:.3f} | relatives only {rel:.3f} | gain {obs - rel:+.3f}\n"
          f"  null mean {p.auc.mean():.3f} sd {p.auc.std():.3f} | "
          f"{int((p.auc >= obs).sum())}/{len(p)} permutations >= observed | p = {pv:.4f}")
pd.DataFrame(summary).round(4).to_csv(OUT / "exp17_openclosed_summary.csv", index=False)
print(f"\nsaved to {OUT.relative_to(REPO)} ({time.time() - t0:.0f}s)")
