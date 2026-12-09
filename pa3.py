"""
MATH 3710 presentation: Which website features are associated with phishing?
Dataset: UCI Phishing Websites (Kaggle CSV copy). Features are coded -1 / 0 / 1.
Put uci-ml-phishing-dataset.csv in the same folder as this script.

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
print(df.columns.tolist())          # check feature names here
print(df.isna().sum().sum(), "missing values")

# Result: -1 = phishing, 1 = legitimate  ->  phishing = 1 for easier reading
df["phishing"] = (df["Result"] == -1).astype(int)
print(df["phishing"].value_counts(normalize=True))

# ---------- 2. Chi-square tests of independence ----------
features = ["SSLfinal_State", "having_IP_Address", "URL_Length", "Prefix_Suffix",
            "web_traffic", "URL_of_Anchor", "Request_URL", "age_of_domain"]
features = [f for f in features if f in df.columns]

rows = []
for f in features:
    table = pd.crosstab(df[f], df["phishing"])
    stat, p, dof, expected = chi2_contingency(table)
    n = table.values.sum()
    cramers_v = np.sqrt(stat / (n * (min(table.shape) - 1)))
    rows.append({"feature": f, "chi2": stat, "df": dof, "p_value": p,
                 "cramers_V": cramers_v, "min_expected": expected.min()})
chi_results = pd.DataFrame(rows).sort_values("cramers_V", ascending=False)
print(chi_results.round(4).to_string(index=False))
# Assumption check: min_expected should be >= 5

# ---------- 3. Logistic regression ----------
# Treat each -1/0/1 feature as categorical
# Prefix_Suffix = 1 never occurs for phishing sites (0 of 1,465 rows), which causes
# perfect separation and breaks the fit. Report it from the chi-square step and
# leave it out of the regression.
model_feats = [f for f in features if f != "Prefix_Suffix"]
formula_full = "phishing ~ " + " + ".join(f"C({f})" for f in model_feats)
full = smf.logit(formula_full, data=df).fit(disp=False)
print(full.summary())

odds = pd.DataFrame({"odds_ratio": np.exp(full.params),
                     "ci_low": np.exp(full.conf_int()[0]),
                     "ci_high": np.exp(full.conf_int()[1]),
                     "p_value": full.pvalues}).round(3)
print(odds)

# ---------- 4. Likelihood ratio test: reduced vs full model ----------
reduced_feats = chi_results["feature"].head(3).tolist()   # top 3 by Cramer's V
formula_red = "phishing ~ " + " + ".join(f"C({f})" for f in reduced_feats)
reduced = smf.logit(formula_red, data=df).fit(disp=False)

lr_stat = 2 * (full.llf - reduced.llf)
lr_df = full.df_model - reduced.df_model
lr_p = chi2.sf(lr_stat, lr_df)
print(f"LRT: statistic={lr_stat:.2f}, df={lr_df:.0f}, p={lr_p:.4g}")
print(f"AIC reduced={reduced.aic:.1f}, full={full.aic:.1f}")

# ---------- 5. Optional: random forest comparison ----------
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

X = pd.get_dummies(df[features].astype(str), drop_first=True)
y = df["phishing"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

lr = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
rf = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_tr, y_tr)
print("Logistic accuracy:", round(accuracy_score(y_te, lr.predict(X_te)), 3))
print("Random forest accuracy:", round(accuracy_score(y_te, rf.predict(X_te)), 3))

# ---------- 6. One figure for the slides ----------
chi_results.plot.barh(x="feature", y="cramers_V", legend=False, figsize=(6, 4))
plt.xlabel("Cramér's V (association with phishing)")
plt.tight_layout()
plt.savefig("cramers_v.png", dpi=200)