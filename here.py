# 12 DATA SCIENCE EXPERIMENTS
# Run one experiment section at a time.
# Required files: Housing.csv, smartphone.csv, titanic/train.csv
# Fill the input list in Experiment 1 before running it.

# ============================================================
# EXPERIMENT 1 - QUARTILES AND MEDIAN
# ============================================================
import pandas as pd

bills = []  # Enter the bill values here
df = pd.DataFrame(bills, columns=["EBSN"])
print("Q1:", df["EBSN"].quantile(.25))
print("Q3:", df["EBSN"].quantile(.75))
print("Median:", df["EBSN"].median())


# ============================================================
# EXPERIMENT 2 - HOUSING DATA VISUALIZATION
# ============================================================
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("Housing.csv")
print(df.head())
print(df.describe())

sns.histplot(df.price, bins=30, kde=True)
plt.show()

sns.scatterplot(data=df, x="area", y="price", hue="furnishingstatus")
plt.show()

for c in ["bedrooms", "bathrooms", "parking"]:
    sns.boxplot(data=df, x=c, y="price")
    plt.show()

sns.boxplot(data=df, x="furnishingstatus", y="price")
plt.show()

sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
plt.show()


# ============================================================
# EXPERIMENT 3 - SMARTPHONE CORRELATION HEATMAP
# ============================================================
df = pd.read_csv("smartphone.csv")
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="Blues", fmt=".2f")
plt.show()


# ============================================================
# EXPERIMENT 4 - BOOTSTRAP SAMPLING
# ============================================================
import numpy as np

df = pd.DataFrame({"DailySteps": np.random.lognormal(7, .5, 10000)})
means = [df.DailySteps.sample(50, replace=True).mean() for _ in range(10)]

plt.hist(means, bins=5, edgecolor="black")
plt.show()
plt.hist(df.DailySteps, bins=50, edgecolor="black")
plt.show()


# ============================================================
# EXPERIMENT 5 - TITANIC WOЕ / INFORMATION VALUE
# ============================================================
df = pd.read_csv("titanic/train.csv").drop(columns=["PassengerId", "Ticket"])

df["Title"] = df.Name.str.extract(r" ([A-Za-z]+)\\.", expand=False).replace(
    {"Mlle": "Miss", "Ms": "Miss", "Mme": "Miss"}
)
df["Cabin"] = df.Cabin.notna().astype(int)
df["Age"] = df.Age.fillna(df.Age.median())
df["Fare"] = df.Fare.fillna(df.Fare.median())
df["Embarked"] = df.Embarked.fillna(df.Embarked.mode()[0])

for c in ["Age", "Fare"]:
    df[c + "Bin"] = pd.qcut(df[c], 5, duplicates="drop")

def woe_iv(col):
    t = df.groupby(col, observed=False).Survived.agg(["count", "sum"])
    t["bad"] = t["count"] - t["sum"]
    t["good_dist"] = t["sum"] / t["sum"].sum()
    t["bad_dist"] = t["bad"] / t["bad"].sum()
    t["woe"] = np.log((t["good_dist"] + 1e-6) / (t["bad_dist"] + 1e-6))
    return t, ((t["good_dist"] - t["bad_dist"]) * t["woe"]).sum()

cols = ["Pclass", "Sex", "Embarked", "Title", "Cabin", "AgeBin", "FareBin"]
iv = {}
for c in cols:
    table, iv[c] = woe_iv(c)
    df[c + "WOE"] = df[c].map(table["woe"])

print(pd.Series(iv).sort_values(ascending=False))
print(df.head())

pd.Series(iv).sort_values().plot(kind="barh")
plt.xlabel("Information Value")
plt.show()


# ============================================================
# EXPERIMENT 6 - BAG OF WORDS
# ============================================================
from sklearn.feature_extraction.text import CountVectorizer

docs = [
    "The football team won the championship after a thrilling match.",
    "Cricket players train hard to improve their batting and bowling skills.",
    "The government announced new economic reforms to boost employment.",
    "Elections are crucial for maintaining democracy in a country."
]
v = CountVectorizer(stop_words="english")
print(pd.DataFrame(v.fit_transform(docs).toarray(), columns=v.get_feature_names_out()))


# ============================================================
# EXPERIMENT 7 - POLYNOMIAL REGRESSION / UNDERFITTING & OVERFITTING
# ============================================================
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

np.random.seed(0)
X = np.linspace(-4, 4, 25).reshape(-1, 1)
yt = .5 * X**2 + X + 2
y = yt + np.random.normal(0, 1.5, X.shape)

plt.figure(figsize=(18, 10))
for i, d in enumerate([1, 2, 5, 10, 15, 20], 1):
    xp = PolynomialFeatures(d).fit_transform(X)
    m = LinearRegression().fit(xp, y)
    yp = m.predict(xp)
    plt.subplot(2, 3, i)
    plt.scatter(X, y, color="gray")
    plt.plot(X, yt, "g")
    plt.plot(X, yp, "r")
    plt.title(f"Degree {d} | MSE: {mean_squared_error(y, yp):.2f}")
    plt.legend(["True Function", "Fit", "Data"])
plt.tight_layout()
plt.show()


# ============================================================
# EXPERIMENT 8 - TITANIC SVM CLASSIFICATION
# ============================================================
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import *

df = sns.load_dataset("titanic")[["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "survived"]]
df["age"] = df.age.fillna(df.age.median())
df["embarked"] = df.embarked.fillna(df.embarked.mode()[0])

for c in ["sex", "embarked"]:
    df[c] = LabelEncoder().fit_transform(df[c])

X, y = df.drop("survived", axis=1), df.survived
a, b, c, d = train_test_split(X, y, test_size=.2, random_state=42)

s = StandardScaler()
a, b = s.fit_transform(a), s.transform(b)

for k in ["linear", "rbf"]:
    m = SVC(kernel=k).fit(a, c)
    p = m.predict(b)
    print("\nKernel:", k)
    print("Accuracy:", accuracy_score(d, p))
    print("Precision:", precision_score(d, p))
    print("Recall:", recall_score(d, p))
    print("F1:", f1_score(d, p))
    sns.heatmap(confusion_matrix(d, p), annot=True, fmt="d")
    plt.title(k)
    plt.show()


# ============================================================
# EXPERIMENT 9 - LINEAR VS SPLINE REGRESSION
# ============================================================
from sklearn.linear_model import Ridge, Lasso, LogisticRegression
from sklearn.preprocessing import SplineTransformer
from sklearn.pipeline import make_pipeline

df = pd.read_csv("Housing.csv")
X, y = df[["area"]], df.price

linear = LinearRegression().fit(X, y)
spline = make_pipeline(
    SplineTransformer(knots=[[X.area.min()], [2000], [X.area.max()]],
                      degree=1, include_bias=False),
    Ridge(alpha=.001)
).fit(X, y)

x = np.linspace(X.area.min(), X.area.max(), 500).reshape(-1, 1)
plt.scatter(X, y, label="Actual")
plt.plot(x, linear.predict(x), "g", label="Linear")
plt.plot(x, spline.predict(x), "r", label="Spline")
plt.xlabel("Area (Square Feet)")
plt.ylabel("Price")
plt.title("Linear vs Spline Regression")
plt.legend()
plt.show()


# ============================================================
# EXPERIMENT 10 - RIDGE VS LASSO
# ============================================================
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True)
a, b, c, d = train_test_split(X, y, test_size=.2, random_state=42)

s = StandardScaler()
a, b = s.fit_transform(a), s.transform(b)

for alpha in [1, 10]:
    r, l = Ridge(alpha).fit(a, c), Lasso(alpha).fit(a, c)
    rp, lp = r.predict(b), l.predict(b)
    print("\\nAlpha:", alpha)
    print("Ridge:", r2_score(d, rp), mean_squared_error(d, rp))
    print("LASSO:", r2_score(d, lp), mean_squared_error(d, lp))
    plt.plot(r.coef_, "bo-", label="Ridge")
    plt.plot(l.coef_, "ro-", label="LASSO")
    plt.title(f"Alpha = {alpha}")
    plt.legend()
    plt.show()


# ============================================================
# EXPERIMENT 11 - GAUSSIAN MIXTURE MODEL
# ============================================================
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

centers = [[0, 0], [5, 5], [0, 5]]
X, y = make_blobs(n_samples=600, centers=centers,
                  cluster_std=[.8, 1, .6], random_state=42)

g = GaussianMixture(3, random_state=42).fit(X)
p = g.predict(X)

print("Actual Means:\\n", centers)
print("Estimated Means:\\n", g.means_)
for i, cov in enumerate(g.covariances_):
    print("Cluster", i + 1, "\\n", cov)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("Actual Clusters")
plt.scatter(X[:, 0], X[:, 1], c=y, cmap="viridis")
plt.scatter(np.array(centers)[:, 0], np.array(centers)[:, 1],
            c="red", marker="x", s=200)

plt.subplot(1, 2, 2)
plt.title("GMM Predicted Clusters")
plt.scatter(X[:, 0], X[:, 1], c=p, cmap="viridis")
plt.scatter(g.means_[:, 0], g.means_[:, 1],
            c="red", marker="x", s=200)
plt.show()


# ============================================================
# EXPERIMENT 12 - FISHER LDA & IMBALANCED LOGISTIC REGRESSION
# ============================================================
from sklearn.datasets import make_classification
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

X, y = make_classification(n_samples=1000, n_features=2, n_informative=2,
                           n_redundant=0, weights=[.9, .1], random_state=42)

print("Covariance Matrix:\\n", np.cov(X.T))

lda = LinearDiscriminantAnalysis(n_components=1)
X_lda = lda.fit_transform(X, y)

plt.hist(X_lda[y == 0], bins=30, alpha=.6, label="Class 0")
plt.hist(X_lda[y == 1], bins=30, alpha=.6, label="Class 1")
plt.title("Fisher LDA Projection")
plt.legend()
plt.show()

print("LDA Projection:\\n", X_lda[:10])
plt.scatter(X_lda, y, c=y)
plt.title("Fisher LDA Projection")
plt.show()

a, b, c, d = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
m = LogisticRegression(class_weight="balanced").fit(a, c)
p = m.predict(b)

print("Coefficients:\\n", m.coef_)
print("Odds Ratios:\\n", np.exp(m.coef_))
print("Classification Report:\\n", classification_report(d, p))
print("Confusion Matrix:\\n", confusion_matrix(d, p))
