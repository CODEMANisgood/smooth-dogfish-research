"""
Predict smooth dogfish (SMD, Mustelus canis) abundance per tow in the
Long Island Sound Trawl Survey from abiotic AND biotic information,
and compare traditional statistical models with machine learning models.

Inputs (pass the folder that holds them as the first argument):
  LIS_Catch_Data_1101.csv              13 other species + tow environment, 1984-2022
  DataReq_BSB,SMD,RCR_84-2024.xlsx     tow table, per-tow SMD counts, rock crab weights

Outputs go to <folder>/models/output/ (or the second argument).

Run:
  pip install pandas numpy openpyxl statsmodels scikit-learn lightgbm xgboost
  python smd_abundance_models.py /path/to/data/folder

Response : SMD count per tow (tows with no SMD record = 0)
Predictors
  abiotic : bottom/surface temperature, bottom/surface salinity, depth,
            latitude, longitude, sediment type, depth stratum, season,
            day of year, hour of tow, year (trend), tow duration
  biotic  : log(1+count) of butterfish, scup, summer flounder, black sea bass,
            striped & northern searobin, windowpane, fourspot, winter flounder,
            spotted, silver & red hake, little skate; log(1+kg) rock crab
Models
  Statistical : season-mean baseline, negative binomial GLM,
                negative binomial GAM (regression splines)
  Machine learning : random forest (Poisson split criterion),
                     LightGBM gradient boosting (Poisson loss),
                     XGBoost gradient boosting (Poisson loss)
Metrics
  count fit     : Poisson deviance, RMSE of log(1+count), Spearman rank r per
                  tow, correlation of the yearly index (mean catch/tow by year x season)
  presence/absence (did the tow catch any smooth dogfish?):
                  AUROC, AUPRC, precision, recall, F1.  Each model's expected
                  count mu is turned into P(present) = 1 - exp(-mu); a tow is
                  called "present" when P >= 0.5 (i.e. mu >= 0.69). AUROC/AUPRC
                  use the ranking only, so they don't depend on that cut-off.
Validation (no tow is ever scored by a model that saw its year)
  1. leave-years-out cross-validation (5 folds, whole years held out)
  2. forward test: train 1992-2016, predict 2017-2022
"""
import sys, os, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_score, recall_score, f1_score)

warnings.filterwarnings("ignore")
SEED = 42
DATA = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DATA, "models", "output")
os.makedirs(OUT, exist_ok=True)

SPECIES = ["BUTTERFISH", "SCUP", "SUMMERFL", "BSB", "STRIPEDSR", "NORTHERNSR",
           "WINDOWPANEFL", "FOURSPOTFL", "WINTERFL", "SPOTTEDHAKE",
           "SILVERHAKE", "REDHAKE", "LITTLESKATE"]


# ----------------------------------------------------------------------------
# 1. Build one row per tow
# ----------------------------------------------------------------------------
def read_sheet(xl, name, header):
    d = pd.read_excel(xl, name, header=header)
    d.columns = [str(c).strip() for c in d.columns]
    for c in d.columns:                       # trailing spaces in ids (data trap)
        if d[c].dtype == object or pd.api.types.is_string_dtype(d[c]):
            d[c] = d[c].astype(str).str.strip()
    return d.replace({".": np.nan, "nan": np.nan})


def build_dataset():
    xl = pd.ExcelFile(os.path.join(DATA, "DataReq_BSB,SMD,RCR_84-2024.xlsx"))
    tows = read_sheet(xl, "LISTS_Tows 1984-2024", 4)
    smd = read_sheet(xl, "LISTS Cnts&Wght_SMD", 4)
    rcr = read_sheet(xl, "LISTS Wght_RCR", 4)
    catch = pd.read_csv(os.path.join(DATA, "LIS_Catch_Data_1101.csv"))
    catch["Sample_Number"] = catch["Sample_Number"].astype(str).str.strip()

    # Positions, depth and site from the workbook (CSV SiteNumber is Excel-mangled,
    # CSV depth is blank for 2022).
    t = tows[["Sample Number", "Latitude", "Longitude", "Depth (m)", "Time Start"]].copy()
    t.columns = ["Sample_Number", "lat", "lon", "depth_wb", "time_wb"]
    for c in ["lat", "lon", "depth_wb"]:
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t["lon"] = -t["lon"].abs()               # spring 2014 longitudes have the wrong sign

    smd = smd[["Sample Number", "TotalCount"]].rename(
        columns={"Sample Number": "Sample_Number", "TotalCount": "SMD"})
    smd["SMD"] = pd.to_numeric(smd["SMD"], errors="coerce")
    smd = smd.groupby("Sample_Number", as_index=False)["SMD"].sum()
    rcr = rcr[["Sample Number", "TotalWeight"]].rename(
        columns={"Sample Number": "Sample_Number", "TotalWeight": "RCR_kg"})
    rcr["RCR_kg"] = pd.to_numeric(rcr["RCR_kg"], errors="coerce")
    rcr = rcr.groupby("Sample_Number", as_index=False)["RCR_kg"].sum()

    d = (catch.merge(t, on="Sample_Number", how="left")
              .merge(smd, on="Sample_Number", how="left")
              .merge(rcr, on="Sample_Number", how="left"))
    d["SMD"] = d["SMD"].fillna(0).round().astype(int)
    d["RCR_kg"] = d["RCR_kg"].fillna(0)         # no record = none caught (1992+)

    for s in SPECIES:
        d[s] = pd.to_numeric(d[f"{s}_NUM"], errors="coerce")
        d["l_" + s] = np.log1p(d[s])
    d["l_RCR"] = np.log1p(d["RCR_kg"])

    d["depth"] = d["Depth_m"].fillna(d["depth_wb"])
    date = pd.to_datetime(d["Date"], format="%m/%d/%Y", errors="coerce")
    d["doy"] = date.dt.dayofyear
    tm = pd.to_datetime(d["TimeStart"], format="%I:%M:%S%p", errors="coerce")
    d["hour"] = tm.dt.hour + tm.dt.minute / 60
    d["season"] = d["Season"].str.strip()
    d["sed"] = d["SedType"].astype(str).str.strip()
    d["dzone"] = d["DepthInterval"].astype(str)
    d["dur"] = d["TowDuration"]
    d = d.rename(columns={"BotTemp": "bt", "SurfTemp": "st",
                          "BotSalin": "bs", "SurfSalin": "ss", "Year": "year"})

    # Analysis window: 1992-2022 (rock crab weighed from 1992, environment
    # mostly complete from 1992). Keep complete cases so all models see the same tows.
    need = ["bt", "st", "bs", "ss", "depth", "lat", "lon", "doy", "hour", "dur"] + \
           ["l_" + s for s in SPECIES]
    d = d[(d.year >= 1992)].dropna(subset=need).reset_index(drop=True)
    return d


ABIOTIC_NUM = ["bt", "st", "bs", "ss", "depth", "lat", "lon", "doy", "hour", "year"]
ABIOTIC_CAT = ["season", "sed", "dzone"]
BIOTIC = ["l_" + s for s in SPECIES] + ["l_RCR"]


# ----------------------------------------------------------------------------
# 2. Models.  Each has fit(train) and predict(test) -> expected count per tow
# ----------------------------------------------------------------------------
class SeasonMean:
    name = "Baseline (season mean)"
    def __init__(self, biotic=True): pass
    def fit(self, tr):
        self.m = tr.groupby("season")["SMD"].mean(); return self
    def predict(self, te):
        return te["season"].map(self.m).fillna(self.m.mean()).values


class NegBin:
    """Negative binomial regression with log(tow minutes/30) offset.
    gam=False: linear terms (+ quadratic temperature and depth) = classic GLM.
    gam=True : natural cubic regression splines (df=4) on continuous abiotic
               terms = a GAM with fixed smoothness."""
    def __init__(self, biotic=True, gam=False):
        self.biotic, self.gam = biotic, gam
        self.name = ("NB GAM" if gam else "NB GLM") + ("" if biotic else " (abiotic only)")
    def formula(self):
        if self.gam:
            terms = [f"cr({v}, df=4)" for v in ["bt", "st", "bs", "ss", "depth",
                                                 "lat", "lon", "doy", "hour"]]
        else:
            terms = ["bt", "I(bt**2)", "st", "bs", "ss", "depth", "I(depth**2)",
                     "lat", "lon", "doy", "hour"]
        terms += ["year", "C(season)", "C(sed)", "C(season):bt", "C(season):doy"]
        if self.biotic:
            terms += BIOTIC
        return "SMD ~ " + " + ".join(terms)
    def _std(self, df):
        df = df.copy()
        for c in ABIOTIC_NUM + BIOTIC:
            df[c] = (df[c] - self.mu[c]) / self.sd[c]
        df["off"] = np.log(df["dur"] / 30.0)
        return df
    def fit(self, tr):
        self.mu, self.sd = tr[ABIOTIC_NUM + BIOTIC].mean(), tr[ABIOTIC_NUM + BIOTIC].std()
        self.res = smf.negativebinomial(self.formula(), self._std(tr),
                                        offset=self._std(tr)["off"]).fit(
                                        method="bfgs", maxiter=2000, disp=0)
        return self
    def predict(self, te):
        s = self._std(te)
        return np.asarray(self.res.predict(s, offset=s["off"]))


def ml_matrix(df, biotic):
    X = df[ABIOTIC_NUM + ["dur"] + (BIOTIC if biotic else [])].copy()
    X["is_fall"] = (df["season"] == "FA").astype(int)
    for s in ["M", "S", "T"]:
        X["sed_" + s] = (df["sed"] == s).astype(int)
    return X


class RF:
    def __init__(self, biotic=True):
        self.biotic = biotic
        self.name = "Random forest" + ("" if biotic else " (abiotic only)")
    def fit(self, tr):
        self.m = RandomForestRegressor(n_estimators=500, criterion="poisson",
                                       min_samples_leaf=5, max_features=0.4,
                                       n_jobs=-1, random_state=SEED)
        self.m.fit(ml_matrix(tr, self.biotic), tr["SMD"]); return self
    def predict(self, te):
        return self.m.predict(ml_matrix(te, self.biotic))


class GBM:
    def __init__(self, biotic=True):
        self.biotic = biotic
        self.name = "LightGBM" + ("" if biotic else " (abiotic only)")
    def fit(self, tr):
        self.m = lgb.LGBMRegressor(objective="poisson", n_estimators=600,
                                   learning_rate=0.02, num_leaves=15,
                                   min_child_samples=20, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.7,
                                   reg_lambda=1.0, random_state=SEED, verbose=-1)
        self.m.fit(ml_matrix(tr, self.biotic), tr["SMD"]); return self
    def predict(self, te):
        return self.m.predict(ml_matrix(te, self.biotic))


class XGB:
    def __init__(self, biotic=True):
        self.biotic = biotic
        self.name = "XGBoost" + ("" if biotic else " (abiotic only)")
    def fit(self, tr):
        self.m = xgb.XGBRegressor(objective="count:poisson", n_estimators=600,
                                  learning_rate=0.02, max_depth=4,
                                  min_child_weight=5, subsample=0.8,
                                  colsample_bytree=0.7, reg_lambda=1.0,
                                  random_state=SEED, n_jobs=-1)
        self.m.fit(ml_matrix(tr, self.biotic), tr["SMD"]); return self
    def predict(self, te):
        return self.m.predict(ml_matrix(te, self.biotic))


def xgb_gain_table(booster_model, label):
    """XGBoost feature importance by gain: 'gain' = average improvement in the
    loss each time the feature is used in a split (XGBoost's standard measure),
    'total_gain' = summed over all splits, 'gain_share' = total_gain as % of all."""
    b = booster_model.get_booster()
    g, tg, w = (b.get_score(importance_type=t) for t in ("gain", "total_gain", "weight"))
    t = pd.DataFrame({"feature": list(g), "gain": list(g.values()),
                      "total_gain": [tg[f] for f in g], "n_splits": [w[f] for f in g]})
    t["gain_share_pct"] = 100 * t.total_gain / t.total_gain.sum()
    t.insert(0, "model", label)
    return t.sort_values("gain", ascending=False).round(3)


def model_list():
    return [SeasonMean(), NegBin(True, False), NegBin(True, True), RF(True), GBM(True),
            XGB(True), NegBin(False, True), GBM(False), XGB(False)]


# ----------------------------------------------------------------------------
# 3. Scoring
# ----------------------------------------------------------------------------
def poisson_dev(y, mu):
    mu = np.clip(mu, 1e-6, None)
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0)
    return 2 * np.mean(t - (y - mu))


def score(df, pred):
    y = df["SMD"].values
    # annual index = mean catch per tow by year and season
    a = df.assign(p=pred).groupby(["year", "season"]).agg(o=("SMD", "mean"), p=("p", "mean"))
    return {
        "poisson_deviance": poisson_dev(y, pred),
        "rmse_log1p": np.sqrt(np.mean((np.log1p(y) - np.log1p(pred)) ** 2)),
        "spearman_tow": spearmanr(y, pred).correlation,
        "annual_index_r": np.corrcoef(np.log1p(a.o), np.log1p(a.p))[0, 1],
        **presence_scores(y, pred),
    }


def presence_scores(y, mu):
    present = (y > 0).astype(int)
    prob = 1 - np.exp(-np.clip(mu, 0, None))   # P(at least one fish | mean mu)
    call = (prob >= 0.5).astype(int)
    return {
        "AUROC": roc_auc_score(present, prob),
        "AUPRC": average_precision_score(present, prob),
        "precision": precision_score(present, call, zero_division=0),
        "recall": recall_score(present, call, zero_division=0),
        "F1": f1_score(present, call, zero_division=0),
    }


def run(df):
    rows, preds = [], {}
    # leave-years-out CV
    years = df["year"].values
    gkf = GroupKFold(n_splits=5)
    for m in model_list():
        oof = np.zeros(len(df))
        for tr_i, te_i in gkf.split(df, groups=years):
            mm = type(m).__new__(type(m)); mm.__dict__ = dict(m.__dict__)
            oof[te_i] = mm.fit(df.iloc[tr_i]).predict(df.iloc[te_i])
        rows.append({"model": m.name, "test": "leave-years-out CV", **score(df, oof)})
        preds[m.name] = oof
        print(f"  CV       {m.name:32s} done")
    # forward test
    tr, te = df[df.year <= 2016], df[df.year >= 2017]
    fitted = {}
    for m in model_list():
        p = m.fit(tr).predict(te)
        rows.append({"model": m.name, "test": "forward 2017-2022", **score(te, p)})
        fitted[m.name] = m
        print(f"  forward  {m.name:32s} done")
    return pd.DataFrame(rows), preds, fitted, tr, te


# ----------------------------------------------------------------------------
# 4. Main
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    df = build_dataset()
    print(f"Tows used: {len(df)} ({df.year.min()}-{df.year.max()}), "
          f"SMD present in {np.mean(df.SMD > 0):.0%}, mean {df.SMD.mean():.2f}/tow")
    res, oof, fitted, tr, te = run(df)
    res = res.round(3)
    res.to_csv(os.path.join(OUT, "model_comparison.csv"), index=False)
    print(res.to_string(index=False))

    out = df[["Sample_Number", "year", "season", "SMD"]].copy()
    for k, v in oof.items():
        out["cv_pred_" + k] = np.round(v, 3)
    out.to_csv(os.path.join(OUT, "tow_predictions_cv.csv"), index=False)

    # Which predictors matter? permutation importance on the forward test set
    gbm = fitted["LightGBM"]
    Xte = ml_matrix(te, True)
    pi = permutation_importance(gbm.m, Xte, te["SMD"], n_repeats=10, random_state=SEED,
                                scoring=lambda est, X, y: -poisson_dev(y.values, est.predict(X)))
    imp = pd.DataFrame({"feature": Xte.columns, "importance": pi.importances_mean,
                        "sd": pi.importances_std}).sort_values("importance", ascending=False)
    imp.to_csv(os.path.join(OUT, "lightgbm_permutation_importance.csv"), index=False)
    print("\nLightGBM permutation importance (drop in fit when shuffled):")
    print(imp.head(15).round(4).to_string(index=False))

    # XGBoost importance by gain, fitted on all 1992-2022 tows
    xg = XGB(True).fit(df)
    gain = xgb_gain_table(xg.m, "XGBoost count model (all factors)")
    gain.to_csv(os.path.join(OUT, "xgboost_gain_importance.csv"), index=False)
    print("\nXGBoost top features by gain:")
    print(gain.drop(columns="model").head(15).to_string(index=False))

    # GLM coefficients on all 1992-2022 data (rate ratios per 1 SD)
    glm = NegBin(True, False).fit(df).res
    coefs = pd.DataFrame({"coef": glm.params, "rate_ratio": np.exp(glm.params),
                          "p_value": glm.pvalues}).round(4)
    coefs.to_csv(os.path.join(OUT, "nb_glm_coefficients.csv"))
    print("\nNB GLM coefficients (continuous terms standardised):")
    print(coefs.to_string())
