"""
Do "seasonal" fish really help predict smooth dogfish, or do they just tell the
model which season it is?

Seasonal species = 80%+ of their mean catch per tow comes from one season
(computed from the data): butterfish (fall), and silver hake, winter flounder,
red hake, fourspot flounder, northern searobin (spring).  The other species and
rock crab are "year-round".

Test 1  Separate spring and fall models (season can't be the signal inside one
        season). Feature sets: abiotic only; + seasonal species; + year-round
        species; + all species.  Models: negative binomial GLM and XGBoost.
        5-fold leave-years-out CV within each season.
Test 2  Pooled spring+fall XGBoost (train 1992-2016, test 2017-2022). Shuffle each
        species group (a) across all tows and (b) only within season. If (a) hurts
        but (b) doesn't, the species were mainly a stand-in for season.
Test 3  Pooled NB GLM: does the effect of each seasonal species differ between
        spring and fall? (species x season interaction, likelihood-ratio test)

Run: python smd_seasonal_species.py /path/to/data/folder   (about 2 min)
"""
import sys, os, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smd_abundance_models import (build_dataset, SPECIES, SEED, DATA, XGB, NegBin,
                                  ml_matrix, poisson_dev, xgb_gain_table)
import smd_abundance_models as base

warnings.filterwarnings("ignore")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DATA, "models", "output")
os.makedirs(OUT, exist_ok=True)


def seasonal_split(df, share=0.8):
    rows = []
    for s in SPECIES + ["RCR_kg"]:
        m = df.groupby("season")[s].mean()
        sp = m["SP"] / (m["SP"] + m["FA"])
        rows.append({"species": s, "spring_share_of_catch": round(sp, 2),
                     "seasonal": "spring" if sp >= share else "fall" if sp <= 1 - share else "year-round"})
    t = pd.DataFrame(rows)
    col = lambda s: "l_RCR" if s == "RCR_kg" else "l_" + s
    seas = [col(s) for s in t[t.seasonal != "year-round"].species]
    year = [col(s) for s in t[t.seasonal == "year-round"].species]
    return t, seas, year


class XGBsub(XGB):
    """XGBoost on abiotic features + a chosen list of species columns."""
    def __init__(self, species_cols):
        self.cols, self.biotic = species_cols, False
    def _X(self, df):
        X = ml_matrix(df, False)
        for c in self.cols:
            X[c] = df[c].values
        return X
    def fit(self, tr):
        import xgboost as xgb
        self.m = xgb.XGBRegressor(objective="count:poisson", n_estimators=600,
                                  learning_rate=0.02, max_depth=4, min_child_weight=5,
                                  subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                                  random_state=SEED, n_jobs=-1)
        self.m.fit(self._X(tr), tr["SMD"]); return self
    def predict(self, te): return self.m.predict(self._X(te))


class NBsub(NegBin):
    """NB GLM on abiotic terms + chosen species (single-season data: no season terms)."""
    def __init__(self, species_cols):
        super().__init__(biotic=False, gam=False); self.cols = species_cols
    def formula(self):
        t = ["bt", "I(bt**2)", "st", "bs", "ss", "depth", "I(depth**2)",
             "lat", "lon", "doy", "hour", "year", "C(sed)"] + self.cols
        return "SMD ~ " + " + ".join(t)
    def fit(self, tr):
        keep = base.BIOTIC
        base.BIOTIC = list(dict.fromkeys(keep + self.cols))
        try: return super().fit(tr)
        finally: base.BIOTIC = keep


def metrics(y, mu):
    pres = (y > 0).astype(int)
    p = 1 - np.exp(-np.clip(mu, 0, None))
    return {"poisson_deviance": poisson_dev(y, mu), "AUROC": roc_auc_score(pres, p),
            "AUPRC": average_precision_score(pres, p)}


if __name__ == "__main__":
    df = build_dataset()
    table, SEAS, YEAR = seasonal_split(df)
    table.to_csv(os.path.join(OUT, "species_seasonality.csv"), index=False)
    print(table.to_string(index=False))
    sets = {"abiotic only": [], "+ seasonal species": SEAS,
            "+ year-round species": YEAR, "+ all species": SEAS + YEAR}

    # ---- Test 1: separate spring and fall models --------------------------------
    rows = []
    for season in ["SP", "FA"]:
        d = df[df.season == season].reset_index(drop=True)
        folds = list(GroupKFold(n_splits=5).split(d, groups=d.year))
        for set_name, cols in sets.items():
            for M, mname in [(NBsub, "NB GLM"), (XGBsub, "XGBoost")]:
                oof = np.zeros(len(d))
                for tr_i, te_i in folds:
                    oof[te_i] = M(cols).fit(d.iloc[tr_i]).predict(d.iloc[te_i])
                rows.append({"season": season, "features": set_name, "model": mname,
                             **metrics(d.SMD.values, oof)})
        print(f"  test 1 {season} done")
    t1 = pd.DataFrame(rows).round(3)
    t1.to_csv(os.path.join(OUT, "seasonal_species_by_season.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\nTest 1: separate spring / fall models (leave-years-out CV)\n" + t1.to_string(index=False))

    # gain importance inside each season (all species)
    g = pd.concat([xgb_gain_table(XGBsub(SEAS + YEAR).fit(df[df.season == s]).m, s)
                   for s in ["SP", "FA"]])
    g.to_csv(os.path.join(OUT, "xgboost_gain_by_season.csv"), index=False)

    # ---- Test 2: pooled model, shuffle species across vs within season ----------
    tr, te = df[df.year <= 2016], df[df.year >= 2017].reset_index(drop=True)
    m = XGBsub(SEAS + YEAR).fit(tr)
    base_dev = poisson_dev(te.SMD.values, m.predict(te))
    rng = np.random.default_rng(SEED)
    rows = []
    for grp, cols in [("seasonal species", SEAS), ("year-round species", YEAR)]:
        for how in ["across all tows", "within season only"]:
            inc = []
            for _ in range(20):
                x = te.copy()
                if how == "across all tows":
                    idx = rng.permutation(len(x)); x[cols] = x[cols].values[idx]
                else:
                    for s in ["SP", "FA"]:
                        w = np.where(x.season == s)[0]
                        x.loc[w, cols] = x.loc[w, cols].values[rng.permutation(len(w))]
                inc.append(poisson_dev(te.SMD.values, m.predict(x)) - base_dev)
            rows.append({"species shuffled": grp, "shuffled": how,
                         "deviance_increase": np.mean(inc), "sd": np.std(inc),
                         "pct_worse": 100 * np.mean(inc) / base_dev})
    t2 = pd.DataFrame(rows).round(3)
    t2.to_csv(os.path.join(OUT, "seasonal_species_shuffle_test.csv"), index=False)
    print(f"\nTest 2: pooled XGBoost, 2017-2022 deviance {base_dev:.3f}\n" + t2.to_string(index=False))

    # ---- Test 3: species x season interaction in a pooled NB GLM ----------------
    z = df.copy()
    for c in SEAS + YEAR + ["bt", "st", "bs", "ss", "depth", "lat", "lon", "doy", "hour", "year"]:
        z[c] = (z[c] - z[c].mean()) / z[c].std()
    z["off"] = np.log(z.dur / 30)
    abio = "bt + I(bt**2) + st + bs + ss + depth + I(depth**2) + lat + lon + doy + hour + year + C(sed) + C(season) + C(season):bt + C(season):doy"
    full_main = smf.negativebinomial(f"SMD ~ {abio} + " + " + ".join(SEAS + YEAR), z,
                                     offset=z.off).fit(method="bfgs", maxiter=3000, disp=0)
    rows = []
    for c in SEAS + YEAR:
        alt = smf.negativebinomial(f"SMD ~ {abio} + " + " + ".join(SEAS + YEAR) + f" + C(season):{c}",
                                   z, offset=z.off).fit(method="bfgs", maxiter=3000, disp=0)
        lr = 2 * (alt.llf - full_main.llf)
        k = [p for p in alt.params.index if ":" + c in p and "season" in p][0]
        rows.append({"species": c[2:], "group": "seasonal" if c in SEAS else "year-round",
                     "rate_ratio_fall_per_SD": np.exp(alt.params[c]),
                     "rate_ratio_spring_per_SD": np.exp(alt.params[c] + alt.params[k]),
                     "LR_p_value_differs_by_season": chi2.sf(max(lr, 0), 1)})
    t3 = pd.DataFrame(rows).round(4)
    t3.to_csv(os.path.join(OUT, "seasonal_species_interaction_glm.csv"), index=False)
    print("\nTest 3: species effect in fall vs spring (NB GLM)\n" + t3.to_string(index=False))
