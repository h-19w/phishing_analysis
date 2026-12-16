# phishing_analysis

A MATH 3710 individual project: **which website features are associated with phishing?**

The purpose of this project is to apply the formulas and mathematical concepts learned in the course to a real-world dataset.

## Objectives
- Analyse a real-world dataset using the concepts taught in this course
- Support the analysis with evidence:
  - relationships
  - results
  - reasons

## Dataset
UCI Machine Learning Repository, *Phishing Websites* dataset (Kaggle CSV copy):
https://www.kaggle.com/datasets/isatish/phishing-dataset-uci-ml-csv

- 11,055 websites, 30 features, 0 missing values
- Features are coded -1 / 0 / 1 (phishing / suspicious / legitimate, depending on the feature)
- Target `Result`: -1 = phishing, 1 = legitimate (recoded to `phishing` = 1 in the script)
- 44.3% of the sites are phishing

Eight features were analysed: `SSLfinal_State`, `having_IP_Address`, `URL_Length`, `Prefix_Suffix`, `web_traffic`, `URL_of_Anchor`, `Request_URL`, `age_of_domain`.

## Methods
1. **Chi-square tests of independence** between each feature and phishing status, with Cramér's V as the effect size (expected-count assumption checked).
2. **Logistic regression** with each feature treated as categorical, reported as odds ratios with 95% confidence intervals.
3. **Likelihood ratio test** comparing a reduced model (top 3 features by Cramér's V) with the full model, plus AIC.
4. **Model comparison** of logistic regression vs random forest (70/30 stratified split).

`Prefix_Suffix` is excluded from the regression: it is never 1 for phishing sites, which causes perfect separation. It is still reported in the chi-square step.

## Results
- All eight features are significantly associated with phishing (p < 0.001 in each chi-square test).
- Strongest associations (Cramér's V): `SSLfinal_State` (0.78) and `URL_of_Anchor` (0.73), then `web_traffic` (0.39) and `Prefix_Suffix` (0.35). `URL_Length` is the weakest (0.07).
- Logistic regression: pseudo R² = 0.70. A legitimate SSL state has an odds ratio of about 0.035 for phishing. `URL_Length = 0` is the only non-significant term (p = 0.54).
- Likelihood ratio test: the full model fits better than the reduced model (LRT = 222.9, df = 5, p ≈ 3.6e-46). AIC is 4558.6 (full) vs 4771.5 (reduced).
- Test accuracy: logistic regression 0.917, random forest 0.929.

These are associations, not proof that a feature causes a site to be phishing.

## How to run
1. Put `uci-ml-phishing-dataset.csv` in the same folder as the script.
2. Install dependencies: `pip install -r requirements.txt`
3. Run: `python phishing_analysis[4].py` (this is the final version)

The script prints all tables and saves `cramers_v.png`.

## Files
- `pa3.py`: final analysis script
- `uci-ml-phishing-dataset.csv`: data
- `cramers_v.png`: figure for the slides
- `requirements.txt`: Python dependencies
