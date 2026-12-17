"""Load and lightly clean the project data from mor_eco.RData.

Usage:
    from src.load_data import load_all
    d = load_all()            # looks for data/mor_eco.RData, then ./mor_eco.RData
    d["labels"]["diet"]       # 0/1 DataFrame, one column per diet label
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
import rdata
from sklearn.preprocessing import MultiLabelBinarizer

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = [ROOT / "data" / "mor_eco.RData", ROOT / "mor_eco.RData"]

# Cleaning decisions (confirmed with the host lab)
DROP_LABELS = {"habitat_types": {"Ge", "UU"}}           # Ge = coding error (confirmed); UU = unknown (pending)
FIX_LABELS = {"habitat_types": {"TDF.GR": ["TDF", "GR"]}}  # likely typo (pending)


def find_data(path=None) -> Path:
    """Return the path of mor_eco.RData.

        Parameters
        ----------
        path : str or Path, optional
            Explicit location. If omitted, ``data/mor_eco.RData`` and then
            ``./mor_eco.RData`` (repository root) are tried.

        Raises
        ------
        FileNotFoundError
            If the file is in none of these places (the dataset is not distributed
            with the repository; see the README).
    """
    if path:
        return Path(path)
    for p in CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "mor_eco.RData not found (looked in: " + ", ".join(str(c) for c in CANDIDATES) + ").\n"
        "The dataset is unpublished and is not distributed with this repository at the host lab's "
        "request; see README.md > Data availability. Place the file at data/mor_eco.RData.\n"
        "Without it you can still check every number of the report against the saved outputs: "
        "python check_report_numbers.py")


def _read_df(path, name):
    """Read one R data frame (``name``) from the .RData file as a pandas DataFrame."""
    return pyreadr.read_r(str(path), use_objects=[name])[name]


def parse_labels(series: pd.Series, trait: str) -> pd.DataFrame:
    """Split 'A-B-C' label strings into a 0/1 matrix.

    Parameters
    ----------
    series : pandas.Series
        One label string per species, codes separated by '-' (e.g. ``'Om-Ap-Sc'``).
    trait : str
        Ecological category (``'diet'``, ``'nesting'``, ``'foraging'`` or ``'habitat'``); selects
        the code fixes (``FIX_LABELS``) and excluded codes (``DROP_LABELS``) to apply.

    Returns
    -------
    pandas.DataFrame
        Species x labels, 1.0 if the species carries the label, else 0.0. Rows with no label
        left after cleaning are all-NaN (e.g. species whose only habitat was 'Ge').
    """
    drop = DROP_LABELS.get(trait, set())
    fix = FIX_LABELS.get(trait, {})

    def clean(s):
        """Split a 'A-B-C' label string, apply the code fixes and drop excluded codes."""
        out = []
        for lab in s.split("-"):
            out.extend(fix.get(lab, [lab]))
        return sorted({lab for lab in out if lab not in drop})

    lists = series.apply(clean)
    mlb = MultiLabelBinarizer()
    M = pd.DataFrame(mlb.fit_transform(lists), index=series.index, columns=mlb.classes_).astype(float)
    M.loc[lists.apply(len) == 0] = np.nan  # e.g. species whose only habitat was 'Ge'
    return M


def phylo_distances(phy, order) -> pd.DataFrame:
    """Patristic (along-the-tree) distance matrix between tips.

    Parameters
    ----------
    phy : dict-like
        Phylogeny as read from the RData file (``edge``, ``edge.length``, ``tip.label``).
    order : list of str
        Species names; rows and columns of the result follow this order.

    Returns
    -------
    pandas.DataFrame
        Symmetric species x species matrix of branch-length distances (Myr): the length of
        the path from one tip up to the most recent common ancestor and down to the other.
    """
    edge = np.asarray(phy["edge"]).astype(int)
    el = np.asarray(phy["edge.length"], float)
    tips = [str(x) for x in phy["tip.label"]]
    parent = {c: (p, l) for (p, c), l in zip(edge, el)}

    def ancestors(n):
        """Map each ancestor of node ``n`` to its distance (branch length) from ``n``."""
        d, out = 0.0, {n: 0.0}
        while n in parent:
            p, l = parent[n]
            d += l
            out[p] = d
            n = p
        return out

    anc = [ancestors(i + 1) for i in range(len(tips))]
    D = np.zeros((len(tips), len(tips)))
    for i in range(len(tips)):
        for j in range(i + 1, len(tips)):
            D[i, j] = D[j, i] = min(anc[i][k] + anc[j][k] for k in anc[i] if k in anc[j])
    return pd.DataFrame(D, index=tips, columns=tips).loc[order, order]


def load_all(path=None) -> dict:
    """Load the whole dataset as a dict of pandas objects.

        Returns
        -------
        dict
            ``eco_raw``   raw ecological table (one row per species);
            ``labels``    {category: 0/1 DataFrame species x label};
            ``mor_ton``   9 measurements for 343 species (0 = body part absent, NaN = missing);
            ``mor_tri``   20 measurements for the 110-species subset;
            ``genus``     genus of each species, parsed from its name;
            ``phy_dist``  species x species patristic distance matrix (Myr).
    """
    path = find_data(path)
    eco = _read_df(path, "tra_edd")
    mor_ton = _read_df(path, "mor_ton")
    mor_tri = _read_df(path, "mor_tri")
    phy = rdata.conversion.convert(rdata.parser.parse_file(str(path)))["phy"]

    labels = {c: parse_labels(eco[c], c) for c in eco.columns}
    return {
        "eco_raw": eco,
        "labels": labels,
        "mor_ton": mor_ton,          # 0 = body part absent (not missing); NaN = missing
        "mor_tri": mor_tri,
        "genus": pd.Series(eco.index.str.split().str[0], index=eco.index, name="genus"),
        "phy_dist": phylo_distances(phy, eco.index),
    }


if __name__ == "__main__":
    d = load_all()
    print("species:", len(d["eco_raw"]), "| genera:", d["genus"].nunique())
    for k, M in d["labels"].items():
        print(f"{k:15s} labels={list(M.columns)}  NA rows={int(M.isna().any(axis=1).sum())}")
    print("mor_ton missing:", d["mor_ton"].isna().sum()[lambda s: s > 0].to_dict())
    print("phylo distance matrix:", d["phy_dist"].shape)
