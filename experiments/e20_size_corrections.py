"""Exp 20: size corrections compared with the src/ pipeline (report, "Size correction and model choice").

Logistic regression (src/models.py, tuned by genus-grouped inner CV) on morphology only, genus-held-out
CV, 3 seeds, fold-averaged macro AUC, for four versions of the measurements:
  ratio      log(trait / Weber's length) + log size + eyeless indicator
  GM         Mosimann geometric-mean log-shape ratios
  raw        log measurements
  residuals  log measurements with allometric residuals fitted on the training folds (SizeResidualizer)
Output: outputs/logs/size_corrections_src_check.log (printed table). Takes about 15 minutes.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from evaluate import run  # noqa: E402
from models import MODELS  # noqa: E402
from common import start_log  # noqa: E402

if __name__ == "__main__":
    start_log("size_corrections_src_check.log")
    logreg = [m for m in MODELS if m.startswith("logreg")][:1]
    print(logreg)
    for feat, kw in [("ratio", {}), ("GM", {}), ("raw", {}), ("raw", {"size_residuals": True})]:
        overall, *_ = run(features=feat, models=logreg, schemes=("genus",), **kw)
        per_task = overall.groupby("task")["macro_auc"].mean()
        print(feat, kw, per_task.round(3).to_dict(), "mean", round(per_task.mean(), 3), flush=True)
