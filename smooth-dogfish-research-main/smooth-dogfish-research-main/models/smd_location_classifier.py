"""
Classify smooth dogfish abundance per tow from LOCATION, and see how much the
other factors add.  Statistical models vs machine learning.

Abundance classes (two separate yes/no targets)
  present : the tow caught at least one smooth dogfish            (~47% of tows)
  high    : the tow caught MORE than the median catch of tows that caught
            any dogfish (median of positive tows = 4, so high = 5+ fish;
            computed from the training years only)                  (~23% of tows)
  Note: the plain median catch over all tows is 0 (53% of tows catch none),
  so "above the overall median" is the same thing as "present".

Feature sets
  location           : latitude, longitude, depth, sediment type, depth stratum
  location + season  : the above + season and day of year (dogfish are migratory,
                       so where they are depends on when the survey is there)
  all factors        : + temperature, salinity, time of tow, year, tow length,
                       and the catch of the 13 other species and rock crab

Models
  Statistical : logistic regression (linear terms), logistic GAM
                (spline surface on lat x lon + splines on depth)
  ML          : random forest, LightGBM, XGBoost classifiers

Metrics: AUROC, AUPRC, precision, recall, F1.  A tow is called positive when
its predicted probability >= the class's share of tows in the training data
(a standard cut-off for unbalanced classes).  AUROC and AUPRC don't use a cut-off.

Validation: 5-fold leave-years-out CV, and forward test (train 1992-2016,
test 2017-2022), same tows as smd_abundance_models.py.

Run: python smd_location_classifier.py /path/to/data/folder
"""
import sys, os, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from patsy import dmatrices, build_design_matrices
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_score, recall_score, f1_score)
import lightgbm as lgb
import xgboost as xgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smd_abundance_models import build_dataset, BIOTIC, SEED, DATA, xgb_gain_table

warnings.filterwarnings("ignore")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DATA, "models", "output")
os.makedirs(OUT, exist_ok=True)

LOC_NUM = ["lat", "lon", "depth"]
FEATURE_SETS = {
    "location": dict(num=LOC_NUM, season=False),
    "location + season": dict(num=LOC_NUM + ["doy"], season=True),
    "all factors": dict(num=LOC_NUM + ["doy", "bt", "st", "bs", "ss", "hour",
                                       "year", "dur"] + BIOTIC, season=True),
}


def make_target(tr, te, target):
    if target == "present":
        return (tr.SMD > 0).astype(int).values, (te.SMD > 0).astype(int).values, 1
    cut = np.median(tr.SMD[tr.SMD > 0])            # training years only
    return (tr.SMD > cut).astype(int).values, (te.SMD > cut).astype(int).values, cut


def ml_matrix(df, fs):
    X = df[fs["num"]].copy()
    for s in ["M", "S", "T"]:
        X["sed_" + s] = (df["sed"] == s).astype(int)
    for z in ["1", "2", "3", "4"]:
        X["zone_" + z] = (df["dzone"] == z).astype(int)
    if fs["season"]:
        X["is_fall"] = (df["season"] == "FA").astype(int)
    return X


class Logit:
    def __init__(self, fs, gam=False):
        self.fs, self.gam = fs, gam
        self.name = "Logistic GAM" if gam else "Logistic regression"
    def formula(self):
        num = self.fs["num"]
        if self.gam:
            # smooth spatial surface: spline in lat, spline in lon, and their product
            t = ["cr(lat, df=5)", "cr(lon, df=6)", "cr(lat, df=3):cr(lon, df=3)",
                 "cr(depth, df=4)"]
            t += [f"cr({v}, df=4)" for v in num if v in ("doy", "bt", "st", "bs", "ss")]
            t += [v for v in num if v not in LOC_NUM + ["doy", "bt", "st", "bs", "ss"]]
        else:
            t = list(num)
        t += ["C(sed)", "C(dzone)"]
        if self.fs["season"]:
            t += ["C(season)"] + (["C(season):doy"] if "doy" in num else [])
        return "y ~ " + " + ".join(t)
    def _std(self, df):
        df = df.copy()
        for c in self.fs["num"]:
            df[c] = (df[c] - self.mu[c]) / self.sd[c]
        return df
    def fit(self, tr, y):
        self.mu, self.sd = tr[self.fs["num"]].mean(), tr[self.fs["num"]].std()
        d = self._std(tr).assign(y=y)
        yy, X = dmatrices(self.formula(), d, return_type="dataframe")
        self.design = X.design_info
        glm = sm.GLM(yy, X, family=sm.families.Binomial())
        # a light ridge penalty keeps the spline surface stable
        self.params = np.asarray(glm.fit_regularized(alpha=1e-4, L1_wt=0.0).params
                                 if self.gam else glm.fit().params)
        return self
    def predict(self, te):
        X = np.asarray(build_design_matrices([self.design], self._std(te))[0])
        return 1 / (1 + np.exp(-X @ self.params))


class RFC:
    name = "Random forest"
    def __init__(self, fs): self.fs = fs
    def fit(self, tr, y):
        self.m = RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                                        max_features=0.5, n_jobs=-1, random_state=SEED)
        self.m.fit(ml_matrix(tr, self.fs), y); return self
    def predict(self, te): return self.m.predict_proba(ml_matrix(te, self.fs))[:, 1]


class LGBC:
    name = "LightGBM"
    def __init__(self, fs): self.fs = fs
    def fit(self, tr, y):
        self.m = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.02, num_leaves=15,
                                    min_child_samples=20, subsample=0.8, subsample_freq=1,
                                    colsample_bytree=0.8, random_state=SEED, verbose=-1)
        self.m.fit(ml_matrix(tr, self.fs), y); return self
    def predict(self, te): return self.m.predict_proba(ml_matrix(te, self.fs))[:, 1]


class XGBC:
    name = "XGBoost"
    def __init__(self, fs): self.fs = fs
    def fit(self, tr, y):
        self.m = xgb.XGBClassifier(n_estimators=500, learning_rate=0.02, max_depth=4,
                                   min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                                   random_state=SEED, n_jobs=-1, eval_metric="logloss")
        self.m.fit(ml_matrix(tr, self.fs), y); return self
    def predict(self, te): return self.m.predict_proba(ml_matrix(te, self.fs))[:, 1]


def models(fs):
    return [Logit(fs, False), Logit(fs, True), RFC(fs), LGBC(fs), XGBC(fs)]


def scores(y, p, cut_prob):
    call = (p >= cut_prob).astype(int)
    return {"AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p),
            "precision": precision_score(y, call, zero_division=0),
            "recall": recall_score(y, call, zero_division=0),
            "F1": f1_score(y, call, zero_division=0), "share_positive": y.mean()}


def evaluate(df, fs_name, fs, target, idx):
    """Return per-model scores for one train/test scheme."""
    rows = []
    for k, m0 in enumerate(models(fs)):
        ys, ps, cuts = [], [], []
        for tr_i, te_i in idx:
            tr, te = df.iloc[tr_i], df.iloc[te_i]
            ytr, yte, _ = make_target(tr, te, target)
            m = type(m0)(fs) if not isinstance(m0, Logit) else Logit(fs, m0.gam)
            ps.append(m.fit(tr, ytr).predict(te)); ys.append(yte)
            cuts.append(np.full(len(te_i), ytr.mean()))
        y, p, c = np.concatenate(ys), np.concatenate(ps), np.concatenate(cuts)
        call_scores = scores(y, p, c)
        rows.append({"target": target, "features": fs_name, "model": m0.name, **call_scores})
    return rows


if __name__ == "__main__":
    df = build_dataset()
    years = df.year.values
    cv_idx = list(GroupKFold(n_splits=5).split(df, groups=years))
    fwd_idx = [(np.where(years <= 2016)[0], np.where(years >= 2017)[0])]
    pos_med = np.median(df.SMD[df.SMD > 0])
    print(f"Tows: {len(df)}; median catch all tows = {df.SMD.median():.0f}; "
          f"median of tows with dogfish = {pos_med:.0f}; 'high' = more than that "
          f"(recomputed from training years in each test)")
    out = []
    for target in ["present", "high"]:
        for fs_name, fs in FEATURE_SETS.items():
            for test_name, idx in [("leave-years-out CV", cv_idx), ("forward 2017-2022", fwd_idx)]:
                for r in evaluate(df, fs_name, fs, target, idx):
                    out.append({"test": test_name, **r})
                print(f"  {target:8s} {fs_name:18s} {test_name} done")
    res = pd.DataFrame(out).round(3)
    res.to_csv(os.path.join(OUT, "location_classifier_comparison.csv"), index=False)
    pd.set_option("display.width", 200)
    print(res.to_string(index=False))

    # XGBoost importance by gain, each target x feature set, fitted on all tows
    gains = []
    for target in ["present", "high"]:
        y, _, _ = make_target(df, df, target)
        for fs_name, fs in FEATURE_SETS.items():
            gains.append(xgb_gain_table(XGBC(fs).fit(df, y).m, f"{target} | {fs_name}"))
    gains = pd.concat(gains)
    gains.to_csv(os.path.join(OUT, "xgboost_gain_importance_classifier.csv"), index=False)
    print("\nXGBoost top 10 features by gain:")
    for k, g in gains.groupby("model", sort=False):
        print(f"\n{k}\n" + g.drop(columns="model").head(10).to_string(index=False))

    # Map-ready layer: P(high catch) on a 0.05-degree grid from the location-only GAM and
    # LightGBM, trained on all 1992-2022 tows
    fs = FEATURE_SETS["location"]
    y, _, cut = make_target(df, df, "high")
    sites = df.assign(lat_r=(df.lat * 20).round() / 20, lon_r=(df.lon * 20).round() / 20)  # 0.05 deg grid
    for m in [Logit(fs, True), LGBC(fs)]:
        sites["p_high_" + m.name.replace(" ", "_")] = m.fit(df, y).predict(df)
    site_tab = (sites.groupby(["lat_r", "lon_r"])
                .agg(tows=("SMD", "size"), mean_smd=("SMD", "mean"),
                     share_high=("SMD", lambda s: np.mean(s > cut)),
                     p_high_GAM=("p_high_Logistic_GAM", "mean"),
                     p_high_LightGBM=("p_high_LightGBM", "mean"))
                .reset_index().round(3))
    site_tab.to_csv(os.path.join(OUT, "site_p_high_catch.csv"), index=False)
    print(f"\nWrote {len(site_tab)} grid cells to site_p_high_catch.csv")
