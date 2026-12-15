"""
MATH 3710 presentation: Which website features are associated with phishing?
Dataset: UCI Phishing Websites (Kaggle CSV copy). Features are coded -1 / 0 / 1.
Put uci-ml-phishing-dataset.csv in the same folder as this script.
All 30 features are analysed.

Setup:  pip install pandas numpy scipy statsmodels scikit-learn matplotlib
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, chi2
import statsmodels.formula.api as smf

# ---------- 1. Load ----------
df = pd.read_csv("uci-ml-phishing-dataset.csv")
df = df.drop(columns=["id"])
print(df.shape)
print(df.isna().sum().sum(), "missing values")

# Result: -1 = phishing, 1 = legitimate  ->  phishing = 1 for easier reading
df["phishing"] = (df["Result"] == -1).astype(int)
print(df["phishing"].value_counts(normalize=True))

features = [c for c in df.columns if c not in ("Result", "phishing")]
print(len(features), "features")

# ---------- 2. Chi-square tests of independence (all 30 features) ----------
rows = []
for f in features:
    table = pd.crosstab(df[f], df["phishing"])
    stat, p, dof, expected = chi2_contingency(table)
    n = table.values.sum()
    cramers_v = np.sqrt(stat / (n * (min(table.shape) - 1)))
    rows.append({"feature": f, "chi2": stat, "df": dof, "p_value": p,
                 "cramers_V": cramers_v, "min_expected": expected.min(),
                 "zero_cell": bool((table.values == 0).any())})
chi_results = pd.DataFrame(rows).sort_values("cramers_V", ascending=False)
print(chi_results.round(4).to_string(index=False))
# Assumption check: min_expected should be >= 5
print("min expected count overall:", round(chi_results["min_expected"].min(), 1))
alpha_bonf = 0.05 / len(features)
print("significant at 0.05:", (chi_results["p_value"] < 0.05).sum(),
      "| at Bonferroni", round(alpha_bonf, 5), ":", (chi_results["p_value"] < alpha_bonf).sum())
print("not significant:", chi_results.loc[chi_results["p_value"] >= 0.05, "feature"].tolist())

# ---------- 3. Logistic regression (all features without a zero cell) ----------
# A feature with a zero cell (Prefix_Suffix = 1 never occurs for phishing sites)
# causes perfect separation and breaks the fit. It is reported in the chi-square
# step and left out of the regression.
excluded = chi_results.loc[chi_results["zero_cell"], "feature"].tolist()
print("left out of regression:", excluded)
model_feats = [f for f in features if f not in excluded]
formula_full = "phishing ~ " + " + ".join(f"C({f})" for f in model_feats)
full = smf.logit(formula_full, data=df).fit(disp=False, maxiter=200)
print("converged:", full.mle_retvals["converged"], "| pseudo R2:", round(full.prsquared, 3))

odds = pd.DataFrame({"odds_ratio": np.exp(full.params),
                     "ci_low": np.exp(full.conf_int()[0]),
                     "ci_high": np.exp(full.conf_int()[1]),
                     "p_value": full.pvalues}).round(3)
print(odds.to_string())

# ---------- 4. Likelihood ratio test: reduced vs full model ----------
ranked = [f for f in chi_results["feature"] if f in model_feats]
reduced_feats = ranked[:8]                      # top 8 by Cramer's V
formula_red = "phishing ~ " + " + ".join(f"C({f})" for f in reduced_feats)
reduced = smf.logit(formula_red, data=df).fit(disp=False)

lr_stat = 2 * (full.llf - reduced.llf)
lr_df = full.df_model - reduced.df_model
lr_p = chi2.sf(lr_stat, lr_df)
print("reduced features:", reduced_feats)
print(f"LRT: statistic={lr_stat:.2f}, df={lr_df:.0f}, p={lr_p:.4g}")
print(f"AIC reduced={reduced.aic:.1f}, full={full.aic:.1f}")
print(f"pseudo R2 reduced={reduced.prsquared:.3f}, full={full.prsquared:.3f}")

# ---------- 5. Random forest comparison ----------
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

X = pd.get_dummies(df[features].astype(str), drop_first=True)
y = df["phishing"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

lr = LogisticRegression(max_iter=2000).fit(X_tr, y_tr)
rf = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_tr, y_tr)
print("Logistic accuracy:", round(accuracy_score(y_te, lr.predict(X_te)), 3))
print("Random forest accuracy:", round(accuracy_score(y_te, rf.predict(X_te)), 3))

# ---------- 6. One figure for the slides (top 15 of 30) ----------
top = chi_results.head(15).iloc[::-1]
top.plot.barh(x="feature", y="cramers_V", legend=False, figsize=(7, 5))
plt.xlabel("Cramér's V (association with phishing), top 15 of 30")
plt.tight_layout()
plt.savefig("cramers_v.png", dpi=200)
