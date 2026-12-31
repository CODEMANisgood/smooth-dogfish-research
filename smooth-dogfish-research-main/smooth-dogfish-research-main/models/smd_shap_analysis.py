"""
What drives the machine learning models, and why do they beat the statistical
ones?  SHAP analysis of the COMBINED (spring + fall) count models, all predictors.

SHAP values are computed with the exact TreeSHAP built into XGBoost / LightGBM
(pred_contribs / pred_interactions), on held-out tows: each tow is explained by
a model that did not see its year (5-fold leave-years-out CV). Units are the
log of expected catch, so a SHAP of +0.69 doubles the predicted catch.

Part 1  Global importance: mean |SHAP| per predictor, XGBoost and LightGBM.
Part 2  Shape of each main effect (XGBoost): how much of the SHAP main effect a
        straight line explains (R2). Low R2 = a curved or threshold effect that
        a linear GLM term cannot follow.
Part 3  Interactions (XGBoost SHAP interaction values): share of each
        predictor's effect that comes through interactions, and the top pairs.
Part 4  Where the gain comes from: held-out error of
          NB GLM  ->  NB GAM (curves, no interactions)
                  ->  XGBoost with depth-1 trees (free-form curves, no interactions)
                  ->  XGBoost depth 2 (pairwise interactions)
                  ->  XGBoost depth 4 (the model used so far)

Run: python smd_shap_analysis.py /path/to/data/folder
"""
import sys, os, warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smd_abundance_models as base
from smd_abundance_models import NegBin, GBM, XGB, ml_matrix, poisson_dev, score

warnings.filterwarnings("ignore")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(base.DATA, "models", "output")

NAMES = {"doy": "day of year", "bt": "bottom temp", "st": "surface temp", "bs": "bottom salinity",
         "ss": "surface salinity", "depth": "depth", "lat": "latitude", "lon": "longitude",
         "hour": "hour of tow", "year": "year", "dur": "tow length", "is_fall": "season (fall)",
         "sed_M": "sediment mud", "sed_S": "sediment sand", "sed_T": "sediment transitional"}
nice = lambda f: NAMES.get(f, f[2:].lower() if f.startswith("l_") else f)


class XGBdepth(XGB):
    def __init__(self, depth):
        super().__init__(True); self.depth = depth
    def fit(self, tr):
        self.m = xgb.XGBRegressor(objective="count:poisson", n_estimators=600 if self.depth > 1 else 2000,
                                  learning_rate=0.02 if self.depth > 1 else 0.03, max_depth=self.depth,
                                  min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
                                  reg_lambda=1.0, random_state=base.SEED, n_jobs=-1)
        self.m.fit(ml_matrix(tr, True), tr["SMD"]); return self


if __name__ == "__main__":
    df = base.build_dataset()
    X = ml_matrix(df, True)
    feats = list(X.columns)
    folds = list(GroupKFold(n_splits=5).split(df, groups=df.year))
    n, k = len(df), len(feats)

    shap_x, shap_l = np.zeros((n, k)), np.zeros((n, k))
    inter = np.zeros((n, k, k))
    for tr, te in folds:
        mx = XGB(True).fit(df.iloc[tr])
        dte = xgb.DMatrix(X.iloc[te])
        b = mx.m.get_booster()
        shap_x[te] = b.predict(dte, pred_contribs=True)[:, :-1]
        inter[te] = b.predict(dte, pred_interactions=True)[:, :-1, :-1]
        ml_ = GBM(True).fit(df.iloc[tr])
        shap_l[te] = ml_.m.predict(X.iloc[te], pred_contrib=True)[:, :-1]

    # ---- Part 1: global importance ---------------------------------------------
    imp = pd.DataFrame({"feature": [nice(f) for f in feats],
                        "xgboost_mean_abs_shap": np.abs(shap_x).mean(0),
                        "lightgbm_mean_abs_shap": np.abs(shap_l).mean(0)})
    for c in ["xgboost", "lightgbm"]:
        imp[c + "_share_pct"] = 100 * imp[c + "_mean_abs_shap"] / imp[c + "_mean_abs_shap"].sum()
    imp = imp.sort_values("xgboost_mean_abs_shap", ascending=False).round(3)
    imp.to_csv(os.path.join(OUT, "shap_importance.csv"), index=False)
    print("Part 1: SHAP importance (held-out tows)\n" + imp.head(15).to_string(index=False))

    # ---- Part 2 & 3: main-effect shape and interactions ------------------------
    main = np.stack([inter[:, j, j] for j in range(k)], 1)       # SHAP main effects
    rows = []
    for j, f in enumerate(feats):
        x, m = X[f].values.astype(float), main[:, j]
        r2 = np.nan
        if np.std(m) > 0 and len(np.unique(x)) > 2:
            r2 = np.corrcoef(x, m)[0, 1] ** 2
        tot_int = np.abs(inter[:, j, :]).sum(1) - np.abs(inter[:, j, j])
        rows.append({"feature": nice(f), "mean_abs_shap": np.abs(shap_x[:, j]).mean(),
                     "main_effect": np.abs(m).mean(), "interaction_part": tot_int.mean(),
                     "interaction_share_pct": 100 * tot_int.mean() / (np.abs(m).mean() + tot_int.mean() + 1e-12),
                     "straight_line_R2_of_main_effect": r2})
    shape = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).round(3)
    shape.to_csv(os.path.join(OUT, "shap_shape_and_interactions.csv"), index=False)
    print("\nPart 2-3: shape and interaction share (XGBoost)\n" + shape.head(15).to_string(index=False))

    pairs = [{"pair": f"{nice(feats[a])} x {nice(feats[b])}",
              "mean_abs_interaction": 2 * np.abs(inter[:, a, b]).mean()}
             for a in range(k) for b in range(a + 1, k)]
    pairs = pd.DataFrame(pairs).sort_values("mean_abs_interaction", ascending=False).round(4)
    pairs.to_csv(os.path.join(OUT, "shap_top_interactions.csv"), index=False)
    print("\nTop interaction pairs\n" + pairs.head(12).to_string(index=False))
    print(f"\nOverall: main effects {np.abs(main).mean(0).sum():.2f}, interactions "
          f"{sum(p['mean_abs_interaction'] for _, p in pairs.iterrows()):.2f} (sum of mean |SHAP|)")

    # dependence curves for the top predictors (binned SHAP main effect), for charts
    dep = []
    for f in ["doy", "bt", "st", "depth", "year", "l_SCUP", "lon", "lat"]:
        j = feats.index(f)
        q = pd.qcut(X[f], 15, duplicates="drop")
        g = pd.DataFrame({"x": X[f].values, "m": main[:, j], "s": shap_x[:, j]}).groupby(q.values, observed=True)
        dep.append(g.agg(x=("x", "mean"), shap_main=("m", "mean"), shap_total=("s", "mean"),
                         n=("x", "size")).assign(feature=nice(f)))
    pd.concat(dep).round(3).to_csv(os.path.join(OUT, "shap_dependence_curves.csv"), index=False)

    # ---- Part 4: ladder from GLM to full XGBoost --------------------------------
    ladder = [("NB GLM (straight lines)", lambda: NegBin(True, False)),
              ("NB GAM (smooth curves)", lambda: NegBin(True, True)),
              ("XGBoost depth 1 (free curves, no interactions)", lambda: XGBdepth(1)),
              ("XGBoost depth 2 (+ pairwise interactions)", lambda: XGBdepth(2)),
              ("XGBoost depth 4 (model used so far)", lambda: XGBdepth(4))]
    rows = []
    for name, make in ladder:
        oof = np.zeros(n)
        for tr, te in folds:
            oof[te] = make().fit(df.iloc[tr]).predict(df.iloc[te])
        s = score(df, oof)
        rows.append({"model": name, "poisson_deviance": s["poisson_deviance"],
                     "rmse_log1p": s["rmse_log1p"], "AUROC": s["AUROC"], "F1": s["F1"]})
    lad = pd.DataFrame(rows).round(3)
    lad.to_csv(os.path.join(OUT, "shap_gain_ladder.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\nPart 4: where the gain comes from (leave-years-out CV)\n" + lad.to_string(index=False))
