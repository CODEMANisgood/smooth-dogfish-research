"""
Full model comparison run twice: WITH the seasonal fish and WITHOUT them.
  with    : environment + all 13 species + rock crab
  without : environment + year-round species + rock crab
            (drops butterfish, silver hake, red hake, winter flounder,
             fourspot flounder, northern searobin)
Same models, tows and tests as smd_abundance_models.py (5-fold leave-years-out
CV and train 1992-2016 / test 2017-2022), spring and fall pooled.
Run: python smd_with_without_seasonal.py /path/to/data/folder
"""
import sys, os
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smd_abundance_models as base
from smd_seasonal_species import seasonal_split

OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(base.DATA, "models", "output")
df = base.build_dataset()
_, SEAS, YEAR = seasonal_split(df)
base.model_list = lambda: [base.NegBin(True, False), base.NegBin(True, True),
                           base.RF(True), base.GBM(True), base.XGB(True)]
res = []
for label, cols in [("with seasonal fish", SEAS + YEAR), ("without seasonal fish", YEAR)]:
    base.BIOTIC = cols                      # species columns every model uses
    r, *_ = base.run(df)
    res.append(r.assign(species=label))
res = pd.concat(res).round(3)
res = res[["species", "test", "model", "AUROC", "AUPRC", "precision", "recall", "F1",
           "poisson_deviance", "rmse_log1p", "spearman_tow", "annual_index_r"]]
res.to_csv(os.path.join(OUT, "with_vs_without_seasonal_fish.csv"), index=False)
pd.set_option("display.width", 220)
print(res.to_string(index=False))
