"""
95% confidence intervals for the combined model comparison.

Method: year-block bootstrap. Tows from the same survey year are not independent,
so whole years are resampled with replacement (2,000 times) from the held-out
predictions, and every metric is recomputed on each resample. Intervals are the
2.5th and 97.5th percentiles. Model differences (the machine learning gain) are
PAIRED: both models are scored on the same resampled years, so the interval is
for the difference itself.

  CV      : leave-years-out predictions, 30 survey years (1992-2022, no 2020)
  forward : trained 1992-2016, tested 2017-2022. Only 5 test years, so these
            intervals are rough; the per-year win counts are the safer summary.

Run: python smd_confidence_intervals.py /path/to/data/folder   (about 2 min)
"""
import sys, os, warnings
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smd_abundance_models as base
from smd_abundance_models import score, poisson_dev

warnings.filterwarnings("ignore")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(base.DATA, "models", "output")
B = 2000
METRICS = ["poisson_deviance", "rmse_log1p", "spearman_tow", "annual_index_r",
           "AUROC", "AUPRC", "precision", "recall", "F1"]
STAT, ML = ["NB GLM", "NB GAM"], ["Random forest", "LightGBM", "XGBoost"]


def boot(d, preds, rng):
    """d: test tows; preds: {model: prediction array}. Returns {model: (B x metrics)}."""
    yrs = d.year.values
    uniq = np.unique(yrs)
    rows_of = {y: np.where(yrs == y)[0] for y in uniq}
    out = {m: np.zeros((B, len(METRICS))) for m in preds}
    for b in range(B):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([rows_of[y] for y in pick])
        # relabel repeated years so the yearly index treats each draw as its own year
        lab = np.concatenate([np.full(len(rows_of[y]), i) for i, y in enumerate(pick)])
        db = d.iloc[idx].assign(year=lab)
        for m, p in preds.items():
            s = score(db, p[idx])
            out[m][b] = [s[k] for k in METRICS]
    return out


def ci(a):
    return np.percentile(a, 2.5, axis=0), np.percentile(a, 97.5, axis=0)


def summarize(d, preds, test, rng):
    bs = boot(d, preds, rng)
    rows = []
    for m, p in preds.items():
        pt = score(d, p); lo, hi = ci(bs[m])
        for j, k in enumerate(METRICS):
            rows.append({"test": test, "model": m, "metric": k, "estimate": pt[k],
                         "ci_low": lo[j], "ci_high": hi[j]})
    # paired gains
    gains = []
    pt = {m: score(d, p) for m, p in preds.items()}
    def add(label, f):
        est = f({m: np.array([pt[m][k] for k in METRICS]) for m in preds})
        b = f(bs)
        for j, k in enumerate(METRICS):
            lo, hi = np.percentile(b[:, j], [2.5, 97.5])
            gains.append({"test": test, "comparison": label, "metric": k, "estimate": est[j],
                          "ci_low": lo, "ci_high": hi,
                          "share_of_resamples_ML_better": np.mean(b[:, j] < 0) if k in ("poisson_deviance", "rmse_log1p") else np.mean(b[:, j] > 0)})
    mean = lambda x, ms: sum(x[m] for m in ms) / len(ms)
    pct = lambda new, old: 100 * (new - old) / old
    dev_first = np.array([k in ("poisson_deviance", "rmse_log1p") for k in METRICS])
    def diff(a_ms, b_ms):
        # error metrics as % change (negative = better), other metrics as plain difference
        return lambda x: np.where(dev_first, pct(mean(x, a_ms), mean(x, b_ms)), mean(x, a_ms) - mean(x, b_ms))
    add("ML average vs statistical average", diff(ML, STAT))
    for m in ML:
        add(f"{m} vs NB GAM", diff([m], ["NB GAM"]))
        add(f"{m} vs NB GLM", diff([m], ["NB GLM"]))
    add("NB GAM vs NB GLM", diff(["NB GAM"], ["NB GLM"]))
    add("LightGBM: all predictors vs abiotic only", diff(["LightGBM"], ["LightGBM (abiotic only)"]))
    add("XGBoost: all predictors vs abiotic only", diff(["XGBoost"], ["XGBoost (abiotic only)"]))
    # per-year wins: in how many test years does the ML average have lower deviance?
    wins = []
    for y, g in d.assign(i=np.arange(len(d))).groupby("year"):
        i = g.i.values
        dm = np.mean([poisson_dev(g.SMD.values, preds[m][i]) for m in ML])
        ds = np.mean([poisson_dev(g.SMD.values, preds[m][i]) for m in STAT])
        wins.append({"test": test, "year": y, "ml_deviance": dm, "stat_deviance": ds,
                     "ml_better": dm < ds})
    return pd.DataFrame(rows), pd.DataFrame(gains), pd.DataFrame(wins)


if __name__ == "__main__":
    df = base.build_dataset()
    rng = np.random.default_rng(base.SEED)
    _, oof, _, _, _ = base.run(df)                       # leave-years-out predictions
    r1, g1, w1 = summarize(df, oof, "leave-years-out CV", rng)
    tr, te = df[df.year <= 2016], df[df.year >= 2017].reset_index(drop=True)
    fwd = {m.name: m.fit(tr).predict(te) for m in base.model_list()}
    r2, g2, w2 = summarize(te, fwd, "forward 2017-2022", rng)

    res, gains, wins = pd.concat([r1, r2]).round(3), pd.concat([g1, g2]).round(3), pd.concat([w1, w2]).round(3)
    res.to_csv(os.path.join(OUT, "model_comparison_ci.csv"), index=False)
    gains.to_csv(os.path.join(OUT, "ml_gain_ci.csv"), index=False)
    wins.to_csv(os.path.join(OUT, "ml_vs_stat_by_year.csv"), index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    fmt = lambda r: f"{r.estimate:.2f} ({r.ci_low:.2f}-{r.ci_high:.2f})"
    for t in res.test.unique():
        w = res[res.test == t].assign(v=lambda x: x.apply(fmt, axis=1)).pivot(index="model", columns="metric", values="v")
        print(f"\n{t}: estimate (95% CI)\n" + w.loc[list(oof), ["poisson_deviance", "AUROC", "AUPRC", "precision", "recall", "F1", "annual_index_r"]].to_string())
    print("\nGains (error metrics: % change, negative = better; others: difference)")
    print(gains[gains.metric.isin(["poisson_deviance", "rmse_log1p", "AUROC", "F1", "annual_index_r"])].to_string(index=False))
    print("\nYears in which the ML average beats the statistical average on deviance:")
    print(wins.groupby("test").ml_better.agg(["sum", "size"]).to_string())
