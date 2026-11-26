# Python code from the notebook (run in Colab/Jupyter; see notebooks/ for outputs)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

df = pd.read_csv("../data/wedding_dataset.csv")
print(df.shape)
df.head()

num_cols = ["Guest_Count", "Duration_Days", "Total_Cost_INR", "Cost_Per_Guest_INR"]
desc = df[num_cols].describe().T
desc["median"] = df[num_cols].median()
desc["skewness"] = df[num_cols].skew()
print(desc.round(2))

print()
print("Missing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

# count of each category
for col in ["Venue_Type", "Ceremony_Type", "Catering_Type", "Season"]:
    print(df[col].value_counts())
    print()

# Distribution of cost
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(df["Total_Cost_INR"], bins=30, color="steelblue")
ax[0].set_title("Total cost distribution")
ax[0].set_xlabel("Total cost (INR)")
ax[1].hist(np.log(df["Total_Cost_INR"]), bins=30, color="steelblue")
ax[1].set_title("Log of total cost")
ax[1].set_xlabel("log(Total cost)")
plt.show()

# Cost by venue type (boxplot)
order = df.groupby("Venue_Type")["Total_Cost_INR"].median().sort_values().index
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, y="Venue_Type", x="Total_Cost_INR", order=order, color="lightblue")
plt.title("Total cost by venue type")
plt.show()

# Guest count vs cost
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="Guest_Count", y="Total_Cost_INR", alpha=0.6)
plt.title("Guest count vs total cost")
plt.show()

print("Correlation (guests, cost):", round(df["Guest_Count"].corr(df["Total_Cost_INR"]), 2))
print("Correlation (duration, cost):", round(df["Duration_Days"].corr(df["Total_Cost_INR"]), 2))

# Premium venues (Resort, Heritage Palace, Beach) vs the rest
df["Premium"] = df["Venue_Type"].isin(["Resort", "Heritage Palace", "Beach Venue"])
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="Guest_Count", y="Total_Cost_INR", hue="Premium", alpha=0.6)
for flag in [True, False]:
    sub = df[df["Premium"] == flag]
    m, c = np.polyfit(sub["Guest_Count"], sub["Total_Cost_INR"], 1)
    x = np.array([sub["Guest_Count"].min(), sub["Guest_Count"].max()])
    plt.plot(x, m * x + c)
plt.title("Each extra guest costs more at premium venues")
plt.show()

# Correlation heatmap
cols = ["Guest_Count", "Duration_Days", "Total_Cost_INR", "Venue_Cost_INR", "Catering_Cost_INR",
        "Decor_Cost_INR", "Photography_Cost_INR", "Other_Cost_INR"]
plt.figure(figsize=(8, 6))
sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="Blues")
plt.title("Correlation heatmap")
plt.show()

# Average cost by year
yearly = df.groupby("Year")["Total_Cost_INR"].mean()
plt.figure(figsize=(8, 4))
plt.plot(yearly.index, yearly.values, marker="o")
plt.title("Average cost by year")
plt.ylim(0, yearly.max() * 1.2)
plt.show()

# Outliers (IQR method)
q1 = df["Total_Cost_INR"].quantile(0.25)
q3 = df["Total_Cost_INR"].quantile(0.75)
iqr = q3 - q1
outliers = df[df["Total_Cost_INR"] > q3 + 1.5 * iqr]
print("Outliers:", len(outliers))
print("Outliers at premium venues:", outliers["Premium"].sum())

y = df["Total_Cost_INR"]

# centre the numerical variables
X = df[["Guest_Count", "Duration_Days"]].copy()
X["Guest_Count"] = X["Guest_Count"] - X["Guest_Count"].mean()
X["Duration_Days"] = X["Duration_Days"] - X["Duration_Days"].mean()

# dummy variables for the categorical columns (first category is the reference)
cats = pd.get_dummies(df[["Venue_Type", "Ceremony_Type", "Catering_Type", "Season"]], drop_first=True).astype(float)

X1 = pd.concat([X, cats], axis=1)

# interaction columns for Model 2
X2 = X1.copy()
for c in [col for col in cats.columns if col.startswith("Venue_Type")]:
    X2["Guest x " + c] = X["Guest_Count"] * cats[c]
X2["Guest x Duration"] = X["Guest_Count"] * X["Duration_Days"]

print("Model 1 variables:", X1.shape[1], "| Model 2 variables:", X2.shape[1])

def run_model(X, y):
    model = LinearRegression().fit(X, y)
    pred = model.predict(X)
    n, k = X.shape
    resid = y - pred
    rss = (resid ** 2).sum()
    tss = ((y - y.mean()) ** 2).sum()
    r2 = 1 - rss / tss
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1)
    rmse = np.sqrt(rss / n)

    # p-values (standard formula)
    A = np.column_stack([np.ones(n), X.values])
    coef = np.concatenate([[model.intercept_], model.coef_])
    sigma2 = rss / (n - k - 1)
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * sigma2)
    t = coef / se
    p = 2 * (1 - stats.t.cdf(np.abs(t), n - k - 1))
    table = pd.DataFrame({"coef": coef, "std_err": se, "p_value": p}, index=["Intercept"] + list(X.columns))

    cv_rmse = -cross_val_score(LinearRegression(), X, y, cv=5, scoring="neg_root_mean_squared_error").mean()
    aic = n * np.log(rss / n) + 2 * (k + 1)
    bic = n * np.log(rss / n) + (k + 1) * np.log(n)
    return {"r2": r2, "adj_r2": adj_r2, "rmse": rmse, "cv_rmse": cv_rmse, "aic": aic, "bic": bic,
            "rss": rss, "n": n, "k": k, "table": table, "pred": pred}

m1 = run_model(X1, y)
m2 = run_model(X2, y)

print("MODEL 1 (no interaction)")
print(m1["table"].round(3))
print("R2:", round(m1["r2"], 3), "| Adj R2:", round(m1["adj_r2"], 3))

print("MODEL 2 (with interaction)")
print(m2["table"].round(3))
print("R2:", round(m2["r2"], 3), "| Adj R2:", round(m2["adj_r2"], 3))

comparison = pd.DataFrame({
    "Model 1": [m1["r2"], m1["adj_r2"], m1["rmse"], m1["cv_rmse"], m1["aic"], m1["bic"]],
    "Model 2": [m2["r2"], m2["adj_r2"], m2["rmse"], m2["cv_rmse"], m2["aic"], m2["bic"]],
}, index=["R-squared", "Adjusted R-squared", "RMSE", "5-fold CV RMSE", "AIC", "BIC"])
print(comparison.round(3))

# partial F-test: are the interaction terms significant together?
extra = m2["k"] - m1["k"]
F = ((m1["rss"] - m2["rss"]) / extra) / (m2["rss"] / (m2["n"] - m2["k"] - 1))
p_F = 1 - stats.f.cdf(F, extra, m2["n"] - m2["k"] - 1)
print()
print("Partial F-test:", round(F, 2), "p-value:", p_F)

# Predicted vs actual
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for a, m, name in zip(ax, [m1, m2], ["Model 1", "Model 2"]):
    a.scatter(m["pred"], y, alpha=0.5)
    a.plot([0, y.max()], [0, y.max()], color="red")
    a.set_title(name + " (R2 = " + str(round(m["r2"], 3)) + ")")
    a.set_xlabel("Predicted")
    a.set_ylabel("Actual")
plt.show()

# Residual plot (Model 2)
plt.figure(figsize=(7, 4))
plt.scatter(m2["pred"], y - m2["pred"], alpha=0.5)
plt.axhline(0, color="red")
plt.title("Model 2 residuals")
plt.xlabel("Predicted")
plt.ylabel("Residual")
plt.show()

# Cost of one extra guest by venue (from Model 2)
t = m2["table"]["coef"]
base = t["Guest_Count"]
rows = [("Banquet Hall (reference)", base)]
for c in [col for col in cats.columns if col.startswith("Venue_Type")]:
    rows.append((c.replace("Venue_Type_", ""), base + t["Guest x " + c]))
per_guest = pd.DataFrame(rows, columns=["Venue", "Cost of 1 extra guest (INR)"]).sort_values("Cost of 1 extra guest (INR)")
print(per_guest.round(0).to_string(index=False))

con = sqlite3.connect(":memory:")
df.drop(columns=["Premium"]).to_sql("weddings", con, index=False)

# lookup table 1: venue tier
tier = pd.DataFrame({
    "Venue_Type": ["Resort", "Heritage Palace", "Beach Venue", "Hotel", "Farmhouse", "Banquet Hall", "Temple Complex", "Outdoor Garden"],
    "Tier": ["Premium", "Premium", "Premium", "Standard", "Standard", "Standard", "Standard", "Standard"]})
tier.to_sql("venue_tier", con, index=False)

# lookup table 2: region of each state
region = pd.DataFrame({
    "State": ["Delhi", "Haryana", "Punjab", "Uttar Pradesh", "Rajasthan", "Gujarat", "Maharashtra", "Goa", "Karnataka",
              "Kerala", "Tamil Nadu", "Telangana", "Andhra Pradesh", "West Bengal", "Madhya Pradesh"],
    "Region": ["North", "North", "North", "North", "North", "West", "West", "West", "South",
               "South", "South", "South", "South", "East", "Central"]})
region.to_sql("state_region", con, index=False)

def q(sql):
    return pd.read_sql_query(sql, con)

print(q("SELECT name FROM sqlite_master WHERE type='table'"))

# Q1: Overall summary (aggregate functions)
q('''
SELECT COUNT(*) AS total_weddings,
       ROUND(AVG(Total_Cost_INR)) AS avg_cost,
       ROUND(AVG(Guest_Count)) AS avg_guests,
       MIN(Total_Cost_INR) AS min_cost,
       MAX(Total_Cost_INR) AS max_cost
FROM weddings
''')

# Q2: Premium vs Standard venue (JOIN + GROUP BY)
q('''
SELECT t.Tier,
       COUNT(*) AS weddings,
       ROUND(AVG(w.Total_Cost_INR)) AS avg_cost,
       ROUND(AVG(w.Guest_Count)) AS avg_guests,
       ROUND(AVG(w.Cost_Per_Guest_INR)) AS cost_per_guest
FROM weddings w
JOIN venue_tier t ON w.Venue_Type = t.Venue_Type
GROUP BY t.Tier
''')

# Q3: Average cost by venue (GROUP BY + HAVING + ORDER BY)
q('''
SELECT Venue_Type, COUNT(*) AS weddings, ROUND(AVG(Total_Cost_INR)) AS avg_cost
FROM weddings
GROUP BY Venue_Type
HAVING COUNT(*) >= 50
ORDER BY avg_cost DESC
''')

# Q4: State ranking (JOIN + RANK window function)
q('''
SELECT RANK() OVER (ORDER BY AVG(w.Total_Cost_INR) DESC) AS rank_no,
       w.State, r.Region,
       COUNT(*) AS weddings,
       ROUND(AVG(w.Total_Cost_INR)) AS avg_cost,
       ROUND(AVG(w.Guest_Count)) AS avg_guests
FROM weddings w
JOIN state_region r ON w.State = r.State
GROUP BY w.State, r.Region
ORDER BY rank_no
''')

# Q5: Year-on-year change (CTE + LAG window function)
q('''
WITH yearly AS (
    SELECT Year, COUNT(*) AS weddings, AVG(Total_Cost_INR) AS avg_cost
    FROM weddings
    GROUP BY Year
)
SELECT Year, weddings, ROUND(avg_cost) AS avg_cost,
       ROUND(100.0 * (avg_cost - LAG(avg_cost) OVER (ORDER BY Year)) / LAG(avg_cost) OVER (ORDER BY Year), 1) AS change_pct
FROM yearly
ORDER BY Year
''')

# Q6: Guest size bands (CASE)
q('''
SELECT CASE WHEN Guest_Count < 200 THEN '1) below 200'
            WHEN Guest_Count < 400 THEN '2) 200-399'
            WHEN Guest_Count < 600 THEN '3) 400-599'
            WHEN Guest_Count < 800 THEN '4) 600-799'
            ELSE '5) 800+' END AS guest_band,
       COUNT(*) AS weddings,
       ROUND(AVG(Total_Cost_INR)) AS avg_cost,
       ROUND(AVG(Cost_Per_Guest_INR)) AS cost_per_guest
FROM weddings
GROUP BY guest_band
ORDER BY guest_band
''')

# Q7: Profile of the top 10% most expensive weddings (NTILE + CTE)
q('''
WITH ranked AS (
    SELECT *, NTILE(10) OVER (ORDER BY Total_Cost_INR DESC) AS decile
    FROM weddings
)
SELECT CASE WHEN decile = 1 THEN 'Top 10%' ELSE 'Other 90%' END AS segment,
       COUNT(*) AS weddings,
       ROUND(AVG(Total_Cost_INR)) AS avg_cost,
       ROUND(AVG(Guest_Count)) AS avg_guests,
       ROUND(100.0 * AVG(Venue_Type IN ('Resort', 'Heritage Palace', 'Beach Venue')), 1) AS pct_premium_venue,
       ROUND(100.0 * SUM(Total_Cost_INR) / (SELECT SUM(Total_Cost_INR) FROM weddings), 1) AS pct_of_total_spend
FROM ranked
GROUP BY segment
''')

# Q8: Weekend vs weekday
q('''
SELECT CASE WHEN Day_of_Week IN ('Saturday', 'Sunday') THEN 'Weekend' ELSE 'Weekday' END AS day_type,
       COUNT(*) AS weddings,
       ROUND(AVG(Total_Cost_INR)) AS avg_cost,
       ROUND(AVG(Guest_Count)) AS avg_guests
FROM weddings
GROUP BY day_type
''')

# Q9: Where does the money go? (average of each cost component by tier, JOIN)
q('''
SELECT t.Tier,
       ROUND(AVG(w.Venue_Cost_INR)) AS venue,
       ROUND(AVG(w.Catering_Cost_INR)) AS catering,
       ROUND(AVG(w.Decor_Cost_INR)) AS decor,
       ROUND(AVG(w.Photography_Cost_INR)) AS photography,
       ROUND(AVG(w.Other_Cost_INR)) AS other
FROM weddings w
JOIN venue_tier t ON w.Venue_Type = t.Venue_Type
GROUP BY t.Tier
''')

# Q10: Ceremony type and catering type combinations (subquery)
q('''
SELECT Ceremony_Type, Catering_Type, COUNT(*) AS weddings, ROUND(AVG(Cost_Per_Guest_INR)) AS cost_per_guest
FROM weddings
GROUP BY Ceremony_Type, Catering_Type
HAVING AVG(Cost_Per_Guest_INR) > (SELECT AVG(Cost_Per_Guest_INR) FROM weddings)
ORDER BY cost_per_guest DESC
''')

