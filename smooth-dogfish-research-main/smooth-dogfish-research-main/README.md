# Smooth dogfish research

Code and summary results for predicting smooth dogfish (*Mustelus canis*) catch in the
Long Island Sound Trawl Survey, comparing statistical models with machine learning.

Research in progress at Stony Brook University, School of Marine and Atmospheric Sciences.
The results below are preliminary and have not been peer reviewed.

## The question

Where and when are smooth dogfish caught in Long Island Sound, what drives it, and do
machine learning models predict the catch better than the statistical models fisheries
scientists usually use?

## Approach

- **Data:** 5,222 survey tows from 1992 to 2022. Smooth dogfish were present in 47% of them.
- **Drivers tested:** environment (bottom and surface temperature, salinity, depth, position,
  sediment, season, day of year) and other animals (catch of 13 other species, plus rock crab).
- **Statistical models:** negative binomial GLM and GAM.
- **Machine learning models:** random forest, LightGBM and XGBoost.
- **Testing:** every model is scored on years it never saw, two ways: leaving whole years
  out in turn, and training on earlier years to predict 2017 to 2022.

## Results so far

Scores from leave-years-out testing. Lower deviance means a better fit to the catch counts;
AUROC measures how well a model separates tows with dogfish from tows without (1.0 is perfect).

| Model | Poisson deviance | AUROC |
|---|---|---|
| Baseline (season average) | 10.43 | 0.62 |
| Negative binomial GLM | 6.29 | 0.89 |
| Negative binomial GAM | 6.21 | 0.89 |
| XGBoost | 5.28 | 0.89 |
| LightGBM | 5.16 | 0.90 |
| Random forest | 5.13 | 0.90 |

- Machine learning models fit the catch counts better than the statistical models, and every
  model beats the seasonal baseline by a wide margin.
- For the simpler question of whether dogfish are present at all, the two families score
  about the same.
- The strongest drivers in the SHAP analysis are day of year, bottom temperature and scup catch.
- Adding the other species improves the fit only a little over environment alone
  (LightGBM deviance 5.16 with them, 5.32 without).

Full tables, including the forward test and confidence intervals, are in `models/output/`.

## Data files you need (not included)

The raw survey data and all tow-by-tow files are left out on purpose. Put these two
files in this folder, next to this README, with these exact names:

| File | What it holds | Used by |
|---|---|---|
| `LIS_Catch_Data_1101.csv` | Catch of 13 species and tow conditions, 1984-2022 | all model scripts, both chart scripts |
| `DataReq_BSB,SMD,RCR_84-2024.xlsx` | Tow table, smooth dogfish counts, rock crab weights, 1984-2024 | all model scripts, `charts/build.py` |

The survey is run by CT DEEP. `.gitignore` stops both files from being committed.

## Run the models

    pip install -r requirements.txt
    python models/smd_abundance_models.py .

Run the other scripts in `models/` the same way. The `.` is the folder holding the data
files. Results go to `models/output/` and replace the files there; give a second folder
name to write somewhere else. The scripts import each other, so keep them together.

| Script | What it does |
|---|---|
| `smd_abundance_models.py` | Cleans and joins the data, then fits and compares the count models |
| `smd_location_classifier.py` | Predicts presence and high catch from location |
| `smd_combined_vs_seasonal.py` | One combined model against separate spring and fall models |
| `smd_shap_analysis.py` | SHAP analysis of the machine learning models |
| `smd_confidence_intervals.py` | 95% confidence intervals (about 9 minutes) |
| `smd_seasonal_species.py` | Tests whether seasonal fish help the prediction |
| `smd_with_without_seasonal.py` | Full comparison with and without the seasonal fish |

There is no separate cleaning script: `build_dataset()` in `smd_abundance_models.py` does
the cleaning and joining for every model script.

## Charts

`charts/build.py` and `charts/build_caution.py` make the summary JSON files in `charts/`.
Both read and write fixed paths under `/mnt/project-files/`, so edit those paths before
running them on another computer. `charts/dashboard_page.html` is the page code that draws
the charts. It needs the Claude dashboard it was written for and will not draw on its own.

## Catch map

`maps/index.html` draws the map from `maps/lis_land.json` (coastline, included) and
`maps/smd_tows.json` (one row per tow, not included). Without the second file the map is
empty. The script that made these two JSON files was not saved, so it is missing here.
Each row of `smd_tows.json` is: latitude, longitude, year, season (0 spring, 1 fall),
dogfish count, site, depth zone, sediment. With that file in place, run
`python -m http.server` inside `maps/` and open the address it prints.

## Left out

- `models/output/tow_predictions_cv.csv`: one row per tow. `smd_abundance_models.py`
  makes it again when you run it.
- `maps/smd_tows.json`: one row per tow.
- `models/output/site_p_high_catch.csv`: grid of catch by location. Some squares hold only one
  tow. `smd_location_classifier.py` makes it again when you run it.

## Package versions

Versions were not written down when the results were first made. The ones in
`requirements.txt` were found by rerunning every script in `models/` on Python 3.13 and
comparing with the saved tables. All tables matched, apart from four
values in `ml_gain_ci.csv` that differ by 0.001.
