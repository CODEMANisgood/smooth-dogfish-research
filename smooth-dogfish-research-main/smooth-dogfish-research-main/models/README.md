# Smooth dogfish abundance models

`smd_abundance_models.py` predicts smooth dogfish catch per tow from abiotic factors
(bottom/surface temperature and salinity, depth, position, sediment, season, day of
year, time of day, year) and biotic factors (catch of the 13 other survey species
plus rock crab weight), and compares statistical models with machine learning.

Run: `pip install pandas numpy openpyxl statsmodels scikit-learn lightgbm`
then `python smd_abundance_models.py <folder with the CSV and xlsx>` (about 30 s).

Data used: 5,222 tows, 1992-2022, with complete environment data
(rock crab weights start 1992; other-species data end 2022).

Outputs in `output/`: model_comparison.csv, tow_predictions_cv.csv,
lightgbm_permutation_importance.csv, nb_glm_coefficients.csv, run_log.txt.

## Location-based abundance classes (`smd_location_classifier.py`, about 1.5 min)

Two yes/no targets: **present** (any smooth dogfish) and **high** (more than the
median catch of tows that caught dogfish, i.e. 5+ fish; median taken from training
years). The median over all tows is 0, so "above the median" alone equals "present".
Feature sets: location only (lat, lon, depth, sediment, depth zone), location + season,
all factors. Models: logistic regression, logistic GAM, random forest, LightGBM, XGBoost.
Metrics: AUROC, AUPRC, precision, recall, F1.
Outputs: output/location_classifier_comparison.csv, output/site_p_high_catch.csv
(0.05-degree grid of observed and predicted chance of a high catch, ready to map).
`smd_abundance_models.py` now also includes XGBoost and reports the same
presence metrics for the count models.
