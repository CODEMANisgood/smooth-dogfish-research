"""
Head-to-head: ONE combined model (spring + fall together) versus SEPARATE spring
and fall models, scored on exactly the same held-out tows.

  combined       : the models from smd_abundance_models.py (season is a predictor)
  separate       : the same model type fitted once on spring tows, once on fall tows
  season-varying : (NB GLM only) one fit where every effect may differ by season

All predictors (environment + all species). Tests: 5-fold leave-years-out CV and
train 1992-2016 / test 2017-2022. Scores are given for all tows and for spring
and fall tows separately.
Run: python smd_combined_vs_seasonal.py /path/to/data/folder
"""
import sys, os, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smd_abundance_models as base
from smd_abundance_models import NegBin, RF, GBM, XGB, BIOTIC, score

warnings.filterwarnings("ignore")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(base.DATA, "models", "output")

CONT = ["bt", "I(bt**2)", "st", "bs", "ss", "depth", "I(depth**2)", "lat", "lon",
        "doy", "hour", "year"]
SPL = ["bt", "st", "bs", "ss", "depth", "lat", "lon", "doy", "hour"]


class NegBinOneSeason(NegBin):
    """NB GLM / GAM for a single season: no season terms in the formula."""
    def formula(self):
        t = [f"cr({v}, df=4)" for v in SPL] + ["year"] if self.gam else list(CONT)
        return "SMD ~ " + " + ".join(t + ["C(sed)"] + BIOTIC)


class NegBinSeasonVarying(NegBin):
    """One NB GLM in which every effect is allowed to differ between seasons."""
    def formula(self):
        return "SMD ~ C(season) * (" + " + ".join(CONT + ["C(sed)"] + BIOTIC) + ")"


class Separate:
    """Fit one copy of a model per season; predict each tow with its season's model."""
    def __init__(self, make): self.make = make
    def fit(self, tr):
        self.m = {s: self.make().fit(tr[tr.season == s]) for s in ["SP", "FA"]}; return self
    def predict(self, te):
        p = np.zeros(len(te))
        for s, m in self.m.items():
            w = (te.season == s).values
            p[w] = m.predict(te[w])
        return p


SETUPS = [
    ("NB GLM", "combined", lambda: NegBin(True, False)),
    ("NB GLM", "season-varying effects", lambda: NegBinSeasonVarying(True, False)),
    ("NB GLM", "separate", lambda: Separate(lambda: NegBinOneSeason(True, False))),
    ("NB GAM", "combined", lambda: NegBin(True, True)),
    ("NB GAM", "separate", lambda: Separate(lambda: NegBinOneSeason(True, True))),
    ("Random forest", "combined", lambda: RF(True)),
    ("Random forest", "separate", lambda: Separate(lambda: RF(True))),
    ("LightGBM", "combined", lambda: GBM(True)),
    ("LightGBM", "separate", lambda: Separate(lambda: GBM(True))),
    ("XGBoost", "combined", lambda: XGB(True)),
    ("XGBoost", "separate", lambda: Separate(lambda: XGB(True))),
]

if __name__ == "__main__":
    df = base.build_dataset()
    yrs = df.year.values
    tests = {"leave-years-out CV": list(GroupKFold(n_splits=5).split(df, groups=yrs)),
             "forward 2017-2022": [(np.where(yrs <= 2016)[0], np.where(yrs >= 2017)[0])]}
    rows = []
    for test, folds in tests.items():
        te_all = np.concatenate([te for _, te in folds])
        d = df.iloc[te_all]
        for model, setup, make in SETUPS:
            p = np.concatenate([make().fit(df.iloc[tr]).predict(df.iloc[te]) for tr, te in folds])
            for scope, w in [("all tows", np.ones(len(d), bool)),
                             ("spring", (d.season == "SP").values), ("fall", (d.season == "FA").values)]:
                rows.append({"test": test, "tows": scope, "model": model, "setup": setup,
                             **score(d[w], p[w])})
            print(f"  {test} {model} {setup} done", flush=True)
    res = pd.DataFrame(rows).round(3)
    res.to_csv(os.path.join(OUT, "combined_vs_seasonal_models.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(res.to_string(index=False))
