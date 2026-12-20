"""Build the self-contained course notebook; preserve the original on first use."""
from pathlib import Path
from textwrap import dedent
import ast
import json
import shutil
import uuid

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(source):
    cells.append({"cell_type": "markdown", "id": uuid.uuid4().hex[:8],
                  "metadata": {}, "source": dedent(source).strip() + "\n"})


def code(source):
    source = dedent(source).strip() + "\n"
    ast.parse(source)
    cells.append({"cell_type": "code", "id": uuid.uuid4().hex[:8],
                  "metadata": {}, "source": source,
                  "execution_count": None, "outputs": []})


md(r"""
# Customer segmentation: prediction, explanation, and uncertainty
**CSE422 machine learning project | revised, reproducible experiment**

**Research question:** Can we improve four-class customer classification, explain
the remaining errors, and identify predictions that need more information?

This is a **supervised multiclass classification** problem: the observed target is
one of A, B, C, or D, rather than a continuous quantity. K-Means separately explores
structure without using those labels. The letters have no supplied business
definitions, so we do not invent customer value, revenue, or campaign outcomes.

The original notebook recorded 49.32% decision-tree, 48.02% KNN, and 49.94% neural
network test accuracy. Those are historical results, not tuning objectives. This
revision uses training-only cross-validation, explicit missing-data experiments,
probability calibration, and a confidence policy chosen before final evaluation.

**Contents**
1. Reproducible setup and data contract
2. Dataset audit and stratified split
3. Exploratory relationships and association heatmaps
4. Preprocessing decisions
5. Original baselines and tuned supervised models
6. Feature ablation and training diagnostics
7. Probability calibration and confidence policy
8. K-Means selection and customer profiles
9. Final supervised evaluation and ROC curves
10. Error analysis, explanations, and example predictions
11. Conclusions, limitations, exports, and course checklist

**Run:** Put the CSV beside this notebook and select **Restart Kernel and Run All**.
The notebook also finds an uploaded CSV in Colab's `/content`. Install the packages
in `requirements.txt` if necessary. The complete five-fold search can take several
minutes on a laptop; progress is printed after each model.

**Evaluation boundary:** The original 20% test partition has already been inspected
in earlier work. We preserve it for comparable reporting and never use it for
tuning, but it is a *previously seen development holdout*, not a new external test.
A fresh independently collected dataset is needed for a final deployment claim.
""")

code(r"""
# 1. Reproducible setup
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

from pathlib import Path
from time import perf_counter
import hashlib
import json
import platform
import warnings
import importlib.metadata

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from IPython.display import display, Markdown
from scipy.stats import chi2_contingency
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, auc, balanced_accuracy_score,
    calinski_harabasz_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, davies_bouldin_score, f1_score, log_loss,
    normalized_mutual_info_score, precision_score, recall_score,
    roc_auc_score, roc_curve, silhouette_score,
)
from sklearn.model_selection import (
    cross_validate, cross_val_predict, RandomizedSearchCV,
    StratifiedKFold, train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler, label_binarize,
)
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

SEED = 42
CV_FOLDS = 5
SEARCH_TRIALS = 12
THREADS = 2
TARGET_SELECTIVE_ACCURACY = 0.70
MIN_POLICY_CASES = 100
np.random.seed(SEED)
thread_limits = threadpool_limits(limits=THREADS)
sns.set_theme(style="whitegrid", context="notebook", palette="colorblind")
plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "bold"})
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 160)

OUTPUT_DIR = Path.cwd() / "output" / "customer_segmentation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def finish_plot(filename):
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=160, bbox_inches="tight")
    plt.show()
    plt.close("all")

package_names = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "seaborn"]
environment = {name: importlib.metadata.version(name) for name in package_names}
environment["python"] = platform.python_version()
display(pd.Series(environment, name="Installed version").to_frame())
print(f"Seed={SEED}; {CV_FOLDS}-fold CV; up to {SEARCH_TRIALS} candidates/model; CPU threads={THREADS}")
""")

md(r"""
## 2. Dataset audit and split
The supplied file contains customer demographics, profession, spending categories,
and a four-class target. Its original source, collection period, label-generation
rules, and meaning of `Var_1` were not supplied; these remain provenance gaps.
`ID` identifies a customer and is excluded from all model inputs.

We first inspect structural quality, then make the original 80/20 stratified split.
All feature/target EDA and model decisions below use **only the training partition**.
The target is encoded as 0–3 for estimator interoperability; those codes are not
treated as ordered measurements. Reports restore the original letters.
""")

code(r"""
# Locate and validate the supplied data without a Colab-only path.
filename = "Customer_Category_Classifier_Dataset.csv"
candidates = [Path.cwd() / filename, Path("/content") / filename]
DATA_PATH = next((path for path in candidates if path.is_file()), None)
if DATA_PATH is None:
    raise FileNotFoundError(f"Place {filename} beside the notebook, then run again.")

df = pd.read_csv(DATA_PATH)
NUMERIC = ["Age", "Work_Experience", "Family_Size"]
CATEGORICAL = ["Gender", "Ever_Married", "Graduated", "Profession", "Spending_Score", "Var_1"]
FEATURES = NUMERIC + CATEGORICAL
EXPECTED_COLUMNS = set(["ID", "Segmentation"] + FEATURES)
if set(df.columns) != EXPECTED_COLUMNS:
    raise ValueError(f"Unexpected schema: {sorted(set(df.columns) ^ EXPECTED_COLUMNS)}")
if df["Segmentation"].isna().any() or set(df["Segmentation"].unique()) != set("ABCD"):
    raise ValueError("Expected nonmissing target labels A, B, C, and D.")
if df["ID"].duplicated().any() or df.duplicated().any():
    raise ValueError("Duplicate IDs/records need review before a customer-level split.")
for column in CATEGORICAL:
    df[column] = df[column].astype(object).where(df[column].notna(), np.nan)
if not pd.to_numeric(df["Age"], errors="coerce").between(0, 120).all():
    raise ValueError("Age has missing, nonnumeric, or implausible entries.")
for column in ["Work_Experience", "Family_Size"]:
    values = df[column].dropna()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Review nonfinite or negative values in {column}.")

DATA_SHA256 = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
X = df[FEATURES].copy()
label_encoder = LabelEncoder().fit(df["Segmentation"])
y = label_encoder.transform(df["Segmentation"])
CLASS_NAMES = label_encoder.classes_.tolist()
LABELS = np.arange(len(CLASS_NAMES))
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)
assert set(X_train.index).isdisjoint(X_test.index)
assert "ID" not in X_train and "Segmentation" not in X_train
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
CV_SPLITS = list(cv.split(X_train, y_train))

dataset_summary = pd.DataFrame({
    "Item": ["Records", "CSV columns", "Predictor columns", "Numeric predictors", "Categorical predictors", "Classes", "Training rows", "Test rows"],
    "Count": [len(df), len(df.columns), len(FEATURES), len(NUMERIC), len(CATEGORICAL), len(CLASS_NAMES), len(X_train), len(X_test)],
})
display(dataset_summary)
display(df.head())
schema = pd.DataFrame({"Type": ["Numeric" if c in NUMERIC else "Categorical" for c in FEATURES],
                       "Training missing (%)": X_train.isna().mean().mul(100),
                       "Training distinct values": X_train.nunique()})
display(schema.round(2))
print("Data SHA-256:", DATA_SHA256)
print("Each CV validation fold is drawn from training rows only.")
""")

code(r"""
# Target balance and identical-feature ambiguity (training partition only).
train_analysis = X_train.assign(Segmentation=label_encoder.inverse_transform(y_train))
class_counts = train_analysis["Segmentation"].value_counts().reindex(CLASS_NAMES)
class_balance = pd.DataFrame({"Training count": class_counts,
                              "Training share (%)": class_counts / len(X_train) * 100})
display(class_balance.round(2))
profile_groups = train_analysis.groupby(FEATURES, dropna=False)["Segmentation"].agg(["size", "nunique"])
conflicting_profiles = profile_groups.loc[profile_groups["nunique"] > 1]
conflict_rows = int(conflicting_profiles["size"].sum())
print(f"Exact duplicate records: {df.duplicated().sum()}; repeated IDs: {df.ID.duplicated().sum()}")
print(f"Training feature profiles with conflicting labels: {len(conflicting_profiles)}")
print(f"Training rows in those profiles: {conflict_rows} ({conflict_rows / len(X_train):.1%})")

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(CLASS_NAMES, class_counts, color=sns.color_palette("colorblind", 4))
ax.set(xlabel="Observed category", ylabel="Training customers", title="Class balance: modest differences, no severe minority class")
for position, count in enumerate(class_counts):
    ax.text(position, count + 15, f"{count:,}", ha="center")
finish_plot("01_class_balance.png")
display(Markdown(
    f"The largest training class represents **{class_counts.max() / len(X_train):.2%}** of customers. "
    "This motivates a majority-class baseline, rather than assuming 25% is the only reference. "
    "Identical inputs with different labels suggest omitted explanatory information or label ambiguity. "
    "These are different customers, so we retain the rows; they do not establish a precise accuracy ceiling."
))
""")

md(r"""
## 3. Exploratory relationships and feature association
Counts alone do not explain prediction difficulty. We compare feature distributions
**within or across observed categories**, and inspect which categories overlap.
Every observation in this section is from the training partition.
""")

code(r"""
# Relationship-focused EDA.
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
sns.boxplot(data=train_analysis, x="Segmentation", y="Age", order=CLASS_NAMES,
            color="#76b7b2", ax=axes[0, 0])
axes[0, 0].set_title("Age overlaps across categories")
profession_mix = pd.crosstab(train_analysis["Profession"], train_analysis["Segmentation"], normalize="index").reindex(columns=CLASS_NAMES)
sns.heatmap(profession_mix, annot=True, fmt=".0%", cmap="Blues", vmin=0, vmax=1, ax=axes[0, 1])
axes[0, 1].set_title("Category share within each profession")
spending_mix = pd.crosstab(train_analysis["Spending_Score"], train_analysis["Segmentation"], normalize="index").reindex(index=["Low", "Average", "High"], columns=CLASS_NAMES)
sns.heatmap(spending_mix, annot=True, fmt=".0%", cmap="Blues", vmin=0, vmax=1, ax=axes[1, 0])
axes[1, 0].set_title("Category share within spending level")
missing_by_class = X_train.isna().assign(Segmentation=train_analysis["Segmentation"]).groupby("Segmentation").mean().T
sns.heatmap(missing_by_class, annot=True, fmt=".1%", cmap="Oranges", ax=axes[1, 1])
axes[1, 1].set_title("Missingness by category")
finish_plot("02_target_relationships.png")
display(train_analysis.groupby("Segmentation")[NUMERIC].agg(["median", "mean"]).round(2))
if "Healthcare" in profession_mix.index:
    display(Markdown(f"Among training healthcare customers, **{profession_mix.loc['Healthcare', 'D']:.1%}** belong to D. "
                     "Profession carries information, but no feature shown here perfectly identifies a category. "
                     "The overlapping age distributions help explain why a simple age rule is insufficient."))
""")

md(r"""
### Correlation and mixed-feature association
The course asks for a heatmap covering inputs and output. Two complementary views
avoid pretending category codes have numeric distances:

* **Spearman correlation** measures monotonic association among numeric predictors.
* **Bias-corrected Cramér's V** measures association among all predictors and the
  categorical output. Numeric predictors are discretized into training-data
  quantile bins for this second view; missingness is an explicit category.

Cramér's V is between 0 and 1, has no sign, and depends on the binning. Neither
heatmap establishes causation. This EDA transformation is not used by the models.
""")

code(r"""
def corrected_cramers_v(left, right):
    table = pd.crosstab(left, right)
    n = table.to_numpy().sum()
    rows, cols = table.shape
    if n <= 1 or min(rows, cols) <= 1:
        return 0.0
    phi2 = chi2_contingency(table, correction=False)[0] / n
    corrected_phi2 = max(0.0, phi2 - ((cols - 1) * (rows - 1)) / (n - 1))
    corrected_rows = rows - ((rows - 1) ** 2) / (n - 1)
    corrected_cols = cols - ((cols - 1) ** 2) / (n - 1)
    denominator = min(corrected_cols - 1, corrected_rows - 1)
    return float(np.sqrt(corrected_phi2 / denominator)) if denominator > 0 else 0.0

association_data = train_analysis.copy()
for column in NUMERIC:
    association_data[column] = pd.qcut(association_data[column], q=5, duplicates="drop").astype(object)
for column in association_data:
    association_data[column] = association_data[column].map(lambda v: "Missing" if pd.isna(v) else str(v))
association = pd.DataFrame(index=association_data.columns, columns=association_data.columns, dtype=float)
for left in association:
    for right in association:
        association.loc[left, right] = 1.0 if left == right else corrected_cramers_v(association_data[left], association_data[right])

fig, axes = plt.subplots(1, 2, figsize=(17, 7))
sns.heatmap(X_train[NUMERIC].corr(method="spearman"), annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, ax=axes[0])
axes[0].set_title("Numeric predictors: Spearman correlation")
sns.heatmap(association, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=axes[1])
axes[1].set_title("All inputs and output: corrected Cramér's V")
finish_plot("03_feature_associations.png")
target_association = association["Segmentation"].drop("Segmentation").sort_values(ascending=False)
display(target_association.rename("Association with target").to_frame().round(3))
display(Markdown(f"The strongest individual association in this view is **{target_association.index[0]}** "
                 f"(V={target_association.iloc[0]:.3f}). Association is a screening description; "
                 "features are retained or investigated through training-only model experiments."))
""")

md(r"""
## 4. Preprocessing decisions
| Problem | Treatment | Reason |
|---|---|---|
| Missing numeric values | Median imputation, with optional missingness indicators | Retains customers; the median is less sensitive to large values. Indicators test whether absence itself carries information. |
| Missing categorical values | Tune mode imputation versus an explicit `Missing` category | Compare a simple baseline with preserving absence instead of assuming the most common value. |
| Nominal categories | One-hot encoding with unknown values ignored | Avoids inventing order for professions, A–D, or `Var_1`. |
| Numeric scales | Standardize for KNN, logistic regression, and MLP | Distance and gradient-based models are scale sensitive. Tree and forest pipelines omit scaling. |
| Native boosting | Preserve numeric NaNs; ordinal codes explicitly marked categorical | Histogram boosting handles missing numeric values and categorical splits. The ordinal codes are **not** treated as continuous quantities. |
| Identifiers / imbalance | Exclude ID; use stratification, a dummy baseline, and macro F1 | ID lacks a justified predictive role; class imbalance is modest, so no automatic oversampling. |

Each candidate owns its own preprocessing pipeline. Imputation, scaling, and
encoding are fitted again inside each CV training fold. The test partition never
fits these transformations. The original-baseline pipelines reproduce the original
preprocessing without new indicators.
""")

code(r"""
def standard_preprocessor(scale=True, indicators=True, columns=None):
    columns = FEATURES if columns is None else list(columns)
    numeric = [c for c in NUMERIC if c in columns]
    categorical = [c for c in CATEGORICAL if c in columns]
    numeric_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=indicators))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent", fill_value="Missing")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ], remainder="drop", sparse_threshold=0)

def native_preprocessor(columns=None):
    columns = FEATURES if columns is None else list(columns)
    numeric = [c for c in NUMERIC if c in columns]
    categorical = [c for c in CATEGORICAL if c in columns]
    return ColumnTransformer([
        ("numeric", "passthrough", numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)),
        ]), categorical),
    ], remainder="drop", sparse_threshold=0)

def model_pipeline(classifier, scale=True, indicators=True, native=False, columns=None):
    prep = native_preprocessor(columns) if native else standard_preprocessor(scale, indicators, columns)
    return Pipeline([("preprocessing", prep), ("classifier", classifier)])

SCORING = {"accuracy": "accuracy", "macro_f1": "f1_macro", "neg_log_loss": "neg_log_loss"}
fitted_models = {}
cv_records = []
training_warning_records = []

def record_cv(name, scores, stage):
    cv_records.append({
        "Model": name, "Stage": stage,
        "CV accuracy": float(np.mean(scores["test_accuracy"])),
        "CV accuracy SD": float(np.std(scores["test_accuracy"])),
        "CV macro F1": float(np.mean(scores["test_macro_f1"])),
        "CV log loss": float(-np.mean(scores["test_neg_log_loss"])),
        "CV training accuracy": float(np.mean(scores["train_accuracy"])),
        "Mean fit seconds": float(np.mean(scores["fit_time"])),
    })
""")

md(r"""
## 5. Supervised baselines and tuning
We retain **KNN, decision tree, and neural network**, satisfying the required neural
network plus at least two other models. Logistic regression tests whether simple
additive structure is enough; random forest and native categorical boosting test
nonlinear interactions with regularization.

All candidates use the **same five stratified folds**. Accuracy is the declared
selection metric, with macro F1 and log loss as diagnostics. Fold standard deviation
describes split variation; it is not a confidence interval. Search maxima can be
optimistic because many configurations are compared. We therefore report the
previously seen holdout separately and do not claim nested-CV unbiased estimates.
""")

code(r"""
# Re-run the original configurations in the current environment, plus a dummy.
baseline_specs = {
    "Majority baseline": DummyClassifier(strategy="most_frequent"),
    "Original decision tree": DecisionTreeClassifier(max_depth=10, random_state=SEED),
    "Original KNN": KNeighborsClassifier(n_neighbors=5),
    "Original neural network": MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=SEED),
}
for name, classifier in baseline_specs.items():
    start = perf_counter()
    estimator = model_pipeline(classifier, scale=True, indicators=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        scores = cross_validate(estimator, X_train, y_train, cv=CV_SPLITS,
                                scoring=SCORING, return_train_score=True,
                                n_jobs=1, error_score="raise")
        estimator.fit(X_train, y_train)
    convergence_count = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    training_warning_records.append({"Model": name, "Convergence warnings": convergence_count})
    record_cv(name, scores, "Original / baseline")
    fitted_models[name] = estimator
    print(f"{name}: CV accuracy={scores['test_accuracy'].mean():.2%}; "
          f"convergence warnings={convergence_count}; {perf_counter() - start:.1f}s", flush=True)
""")

code(r"""
# Bounded, reproducible searches: regularize rather than only enlarging models.
common_preprocessing_space = {
    "preprocessing__numeric__imputer__add_indicator": [False, True],
    "preprocessing__categorical__imputer__strategy": ["most_frequent", "constant"],
}
search_specs = {
    "Tuned decision tree": (
        model_pipeline(DecisionTreeClassifier(random_state=SEED), scale=False),
        {**common_preprocessing_space,
         "classifier__max_depth": [3, 4, 5, 6, 8, 10, None],
         "classifier__min_samples_leaf": [5, 10, 20, 40, 80],
         "classifier__ccp_alpha": [0.0, 0.0005, 0.001, 0.003]},
    ),
    "Tuned KNN": (
        model_pipeline(KNeighborsClassifier()),
        {**common_preprocessing_space,
         "classifier__n_neighbors": [11, 21, 31, 51, 71, 101],
         "classifier__weights": ["uniform", "distance"],
         "classifier__p": [1, 2]},
    ),
    "Tuned logistic regression": (
        model_pipeline(LogisticRegression(max_iter=1500, random_state=SEED)),
        {**common_preprocessing_space,
         "classifier__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
    ),
    "Tuned neural network": (
        model_pipeline(MLPClassifier(max_iter=600, early_stopping=True,
                                    validation_fraction=0.15, n_iter_no_change=25,
                                    random_state=SEED)),
        {**common_preprocessing_space,
         "classifier__hidden_layer_sizes": [(32,), (64,), (32, 16), (64, 32)],
         "classifier__alpha": [0.001, 0.01, 0.1, 1.0],
         "classifier__learning_rate_init": [0.0005, 0.001, 0.003],
         "classifier__batch_size": [128, 256]},
    ),
    "Tuned random forest": (
        model_pipeline(RandomForestClassifier(n_estimators=250, n_jobs=THREADS,
                                              random_state=SEED), scale=False),
        {**common_preprocessing_space,
         "classifier__max_depth": [6, 10, 16, None],
         "classifier__min_samples_leaf": [3, 5, 10, 20],
         "classifier__max_features": ["sqrt", 0.6, 1.0]},
    ),
    "Tuned categorical boosting": (
        model_pipeline(HistGradientBoostingClassifier(
            categorical_features=list(range(len(NUMERIC), len(FEATURES))),
            early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=25, random_state=SEED,
        ), native=True),
        {"classifier__max_iter": [200, 350, 500],
         "classifier__learning_rate": [0.03, 0.06, 0.1],
         "classifier__max_leaf_nodes": [7, 15, 31],
         "classifier__min_samples_leaf": [20, 40, 80],
         "classifier__l2_regularization": [0.1, 1.0, 5.0, 15.0]},
    ),
}

searches = {}
for name, (estimator, parameter_space) in search_specs.items():
    start = perf_counter()
    print(f"Searching {name} ...", flush=True)
    search = RandomizedSearchCV(
        estimator, parameter_space, n_iter=SEARCH_TRIALS, scoring=SCORING,
        refit="accuracy", cv=CV_SPLITS, random_state=SEED, n_jobs=1,
        return_train_score=True, error_score="raise",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        search.fit(X_train, y_train)
    convergence_count = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    training_warning_records.append({"Model": name, "Convergence warnings": convergence_count})
    searches[name] = search
    fitted_models[name] = search.best_estimator_
    results = search.cv_results_
    position = search.best_index_
    cv_records.append({
        "Model": name, "Stage": "Tuned",
        "CV accuracy": float(results["mean_test_accuracy"][position]),
        "CV accuracy SD": float(results["std_test_accuracy"][position]),
        "CV macro F1": float(results["mean_test_macro_f1"][position]),
        "CV log loss": float(-results["mean_test_neg_log_loss"][position]),
        "CV training accuracy": float(results["mean_train_accuracy"][position]),
        "Mean fit seconds": float(results["mean_fit_time"][position]),
    })
    pd.DataFrame(results).to_csv(OUTPUT_DIR / (name.lower().replace(" ", "_") + "_search.csv"), index=False)
    print(f"  best CV accuracy={search.best_score_:.2%}; "
          f"macro F1={cv_records[-1]['CV macro F1']:.3f}; "
          f"convergence warnings={convergence_count}; elapsed={perf_counter() - start:.1f}s", flush=True)
    print("  selected:", search.best_params_, flush=True)

cv_results = pd.DataFrame(cv_records).sort_values("CV accuracy", ascending=False).reset_index(drop=True)
winner_name = cv_results.iloc[0]["Model"]
winner = fitted_models[winner_name]
display(cv_results.round(4))
display(pd.DataFrame(training_warning_records))
display(Markdown(f"**The classifier selected using training-only CV is {winner_name}.** "
                 "Its identity is frozen before looking at this run's test predictions."))
""")

code(r"""
# Visualize validation performance and the overfitting gap.
plot_order = cv_results.sort_values("CV accuracy")
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
axes[0].barh(plot_order["Model"], plot_order["CV accuracy"], xerr=plot_order["CV accuracy SD"], color="#4e79a7", capsize=3)
axes[0].set(xlim=(0, 0.75), xlabel="Mean validation accuracy (error bars: fold SD)", title="Model selection uses CV, not test ranking")
positions = np.arange(len(plot_order))
axes[1].barh(positions - 0.18, plot_order["CV training accuracy"], height=0.35, label="Training folds", color="#f28e2b")
axes[1].barh(positions + 0.18, plot_order["CV accuracy"], height=0.35, label="Validation folds", color="#4e79a7")
axes[1].set(yticks=positions, yticklabels=plot_order["Model"], xlim=(0, 1), xlabel="Accuracy", title="Training–validation gaps")
axes[1].legend()
finish_plot("04_cv_comparison.png")

mlp_classifier = fitted_models["Tuned neural network"].named_steps["classifier"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(mlp_classifier.loss_curve_)
axes[0].set(xlabel="Epoch", ylabel="Training loss", title="Tuned neural network learning curve")
axes[1].plot(mlp_classifier.validation_scores_)
axes[1].axvline(np.argmax(mlp_classifier.validation_scores_), linestyle="--", color="gray", label="Best internal validation epoch")
axes[1].set(xlabel="Epoch", ylabel="Internal validation accuracy", title="Early stopping monitors separate training-subset rows")
axes[1].legend()
finish_plot("05_neural_network_training.png")
print(f"Tuned MLP epochs run: {mlp_classifier.n_iter_}; max allowed: {mlp_classifier.max_iter}")
""")

md(r"""
## 6. Feature ablation: what information matters?
Holding the selected classifier's hyperparameters fixed, we remove feature groups
and repeat the same training-only folds. This asks whether demographics and the
undocumented `Var_1` materially help prediction. It is an explanatory sensitivity
analysis, **not an additional round of test-based model selection**.

The complete nine-feature winner remains the declared classifier. A performance
change alone does not establish fairness, causal influence, or permission to use
demographic data in a real decision system.
""")

code(r"""
ablation_sets = {
    "All nine predictors": FEATURES,
    "Without Gender": [c for c in FEATURES if c != "Gender"],
    "Without Var_1": [c for c in FEATURES if c != "Var_1"],
    "Without Gender and Var_1": [c for c in FEATURES if c not in ["Gender", "Var_1"]],
}
ablation_records = []
is_native_winner = isinstance(winner.named_steps["classifier"], HistGradientBoostingClassifier)
for description, columns in ablation_sets.items():
    reduced = clone(winner)
    if is_native_winner:
        reduced.set_params(preprocessing=native_preprocessor(columns))
        number_numeric = sum(c in columns for c in NUMERIC)
        reduced.set_params(classifier__categorical_features=list(range(number_numeric, len(columns))))
    else:
        old_prep = winner.named_steps["preprocessing"]
        old_numeric = old_prep.named_transformers_["numeric"]
        reduced.set_params(preprocessing=standard_preprocessor(
            scale="scaler" in old_numeric.named_steps,
            indicators=old_numeric.named_steps["imputer"].add_indicator,
            columns=columns,
        ))
        reduced.set_params(preprocessing__categorical__imputer__strategy=
                           old_prep.named_transformers_["categorical"].named_steps["imputer"].strategy)
    scores = cross_validate(reduced, X_train[columns], y_train, cv=CV_SPLITS,
                            scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
                            n_jobs=1, error_score="raise")
    ablation_records.append({"Experiment": description, "CV accuracy": scores["test_accuracy"].mean(),
                             "CV accuracy SD": scores["test_accuracy"].std(),
                             "CV macro F1": scores["test_macro_f1"].mean()})
ablation_results = pd.DataFrame(ablation_records)
ablation_results["Change vs all features (pp)"] = (ablation_results["CV accuracy"] - ablation_results.iloc[0]["CV accuracy"]) * 100
display(ablation_results.round(4))
""")

md(r"""
## 7. Probability quality and a confidence-aware policy
A prediction probability is not automatically a reliable confidence estimate.
We compare the selected classifier with cross-validated sigmoid calibration using
**out-of-fold (OOF) training predictions**, then choose the version with lower
multiclass log loss. Calibration uses its own inner three-fold split; it never
sees the outer validation labels when fitting.

We also report the multiclass Brier score, defined here as the **sum over all four
classes** of squared probability errors, averaged over customers (range 0–2).
The reliability plot compares maximum probability with observed correctness; it
describes *top-label* calibration, not four separate one-vs-rest curves.

The confidence policy aims for 70% OOF accuracy among at least 100 accepted
customers. Among thresholds meeting that target, choose the one with greatest
coverage. If none meets it, explicitly report that failure and use the most accurate
eligible threshold as a fallback. This target is an empirical development goal,
not a guarantee. OOF estimates still inherit model-selection optimism because
hyperparameters were chosen on these training rows; fully nested selection or new
validation data would be stronger.
""")

code(r"""
def multiclass_brier(y_true, probabilities):
    observed = np.eye(len(CLASS_NAMES))[np.asarray(y_true)]
    return float(np.mean(np.sum((probabilities - observed) ** 2, axis=1)))

def top_label_bins(y_true, probabilities, n_bins=8):
    frame = pd.DataFrame({"Confidence": probabilities.max(axis=1),
                          "Correct": probabilities.argmax(axis=1) == np.asarray(y_true)})
    frame["Bin"] = pd.cut(frame["Confidence"], np.linspace(0, 1, n_bins + 1), include_lowest=True)
    return frame.groupby("Bin", observed=True).agg(Confidence=("Confidence", "mean"),
                                                   Accuracy=("Correct", "mean"), Count=("Correct", "size"))

print("Generating training OOF probabilities for confidence analysis ...", flush=True)
raw_oof = cross_val_predict(clone(winner), X_train, y_train, cv=CV_SPLITS,
                             method="predict_proba", n_jobs=1)
calibration_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + 1)
calibration_template = CalibratedClassifierCV(
    estimator=clone(winner), method="sigmoid", cv=calibration_cv, ensemble=False, n_jobs=1
)
calibrated_oof = cross_val_predict(calibration_template, X_train, y_train,
                                   cv=CV_SPLITS, method="predict_proba", n_jobs=1)
calibration_results = pd.DataFrame([
    {"Probability model": name, "OOF log loss": log_loss(y_train, proba, labels=LABELS),
     "OOF Brier (sum over classes)": multiclass_brier(y_train, proba),
     "OOF accuracy": accuracy_score(y_train, proba.argmax(axis=1))}
    for name, proba in [("Uncalibrated", raw_oof), ("Sigmoid calibrated", calibrated_oof)]
])
use_calibration = bool(calibration_results.iloc[1]["OOF log loss"] < calibration_results.iloc[0]["OOF log loss"])
policy_probabilities = calibrated_oof if use_calibration else raw_oof
policy_model = clone(calibration_template).fit(X_train, y_train) if use_calibration else winner
policy_model_name = "Sigmoid calibrated" if use_calibration else "Uncalibrated"
display(calibration_results.round(4))
print("Probability model selected by training OOF log loss:", policy_model_name)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for name, proba in [("Raw", raw_oof), ("Sigmoid", calibrated_oof)]:
    bins = top_label_bins(y_train, proba)
    axes[0].plot(bins["Confidence"], bins["Accuracy"], marker="o", label=name)
    axes[1].hist(proba.max(axis=1), bins=np.linspace(0.25, 1, 16), alpha=0.45, label=name)
axes[0].plot([0, 1], [0, 1], "k--", label="Ideal")
axes[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean maximum predicted probability", ylabel="Observed accuracy", title="Training OOF top-label reliability")
axes[1].set(xlabel="Maximum predicted probability", ylabel="Training customers", title="Confidence distribution")
axes[0].legend(); axes[1].legend()
finish_plot("06_probability_calibration.png")
""")

code(r"""
def wilson_interval(correct, count, z=1.96):
    if count == 0:
        return (np.nan, np.nan)
    fraction = correct / count
    denominator = 1 + z * z / count
    centre = (fraction + z * z / (2 * count)) / denominator
    half = z * np.sqrt(fraction * (1 - fraction) / count + z * z / (4 * count * count)) / denominator
    return (float(max(0, centre - half)), float(min(1, centre + half)))

def selective_summary(y_true, probabilities, threshold):
    accepted = probabilities.max(axis=1) >= threshold
    count = int(accepted.sum())
    correct = int(np.sum(probabilities[accepted].argmax(axis=1) == np.asarray(y_true)[accepted])) if count else 0
    low, high = wilson_interval(correct, count)
    return {"Threshold": float(threshold), "Accepted": count, "Coverage": float(accepted.mean()),
            "Accepted accuracy": correct / count if count else np.nan,
            "Wilson 95% low": low, "Wilson 95% high": high}

policy_curve = pd.DataFrame([selective_summary(y_train, policy_probabilities, t)
                             for t in np.round(np.arange(0.25, 0.951, 0.025), 3)])
eligible = policy_curve.loc[policy_curve["Accepted"] >= MIN_POLICY_CASES]
if eligible.empty:
    raise ValueError("Not enough training customers for the declared confidence policy.")
meeting_target = eligible.loc[eligible["Accepted accuracy"] >= TARGET_SELECTIVE_ACCURACY]
policy_target_met = not meeting_target.empty
chosen_policy = (meeting_target.sort_values(["Coverage", "Threshold"], ascending=[False, True]).iloc[0]
                 if policy_target_met else eligible.sort_values(["Accepted accuracy", "Coverage"], ascending=False).iloc[0])
FROZEN_THRESHOLD = float(chosen_policy["Threshold"])
display(policy_curve.round(4))
print(f"Frozen confidence threshold: {FROZEN_THRESHOLD:.3f}; training target met: {policy_target_met}")
print(f"OOF coverage={chosen_policy['Coverage']:.1%}; accepted accuracy={chosen_policy['Accepted accuracy']:.1%}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(eligible["Coverage"], eligible["Accepted accuracy"], marker="o", color="#4e79a7")
ax.axhline(TARGET_SELECTIVE_ACCURACY, linestyle="--", color="gray", label="Declared 70% development target")
ax.scatter([chosen_policy["Coverage"]], [chosen_policy["Accepted accuracy"]], color="#e15759", s=100, zorder=5, label=f"Frozen threshold {FROZEN_THRESHOLD:.3f}")
ax.set(xlabel="Fraction of customers accepted", ylabel="Accuracy among accepted customers", ylim=(0, 1), title="Training OOF accuracy–coverage tradeoff")
ax.legend()
finish_plot("07_confidence_policy.png")
""")

md(r"""
## 8. Unsupervised learning: K-Means and customer profiles
K-Means receives **training predictors only**, never the target. We standardize
numeric values and one-hot encode categories, then compare k=2…10 using inertia,
sampled silhouette, Davies–Bouldin, and Calinski–Harabasz scores. The chosen k
maximizes silhouette, with the smaller k winning an exact tie.

K-Means uses Euclidean distance; one-hot categorical mismatches and standardized
numeric distances have an implicit weighting. These clusters are exploratory,
not proof of natural market segments. PCA is only a two-dimensional visualization.
The clustering need not produce four groups or reproduce A–D.
""")

code(r"""
cluster_preprocessor = standard_preprocessor(scale=True, indicators=True)
cluster_matrix = cluster_preprocessor.fit_transform(X_train)
cluster_runs = {}
cluster_metrics = []
for k in range(2, 11):
    model = KMeans(n_clusters=k, n_init=15, random_state=SEED)
    labels = model.fit_predict(cluster_matrix)
    cluster_runs[k] = model
    cluster_metrics.append({"k": k, "Inertia": model.inertia_,
                            "Silhouette": silhouette_score(cluster_matrix, labels, sample_size=min(2000, len(X_train)), random_state=SEED),
                            "Davies–Bouldin": davies_bouldin_score(cluster_matrix, labels),
                            "Calinski–Harabasz": calinski_harabasz_score(cluster_matrix, labels)})
cluster_selection = pd.DataFrame(cluster_metrics)
best_k = int(cluster_selection.sort_values(["Silhouette", "k"], ascending=[False, True]).iloc[0]["k"])
kmeans_model = cluster_runs[best_k]
cluster_labels = kmeans_model.labels_
display(cluster_selection.round(4))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(cluster_selection["k"], cluster_selection["Inertia"], marker="o")
axes[0].set(xlabel="k", ylabel="Within-cluster SSE / inertia", title="Elbow evidence")
axes[1].plot(cluster_selection["k"], cluster_selection["Silhouette"], marker="o")
axes[1].axvline(best_k, color="#e15759", linestyle="--", label=f"Selected k={best_k}")
axes[1].set(xlabel="k", ylabel="Sampled silhouette", title="Quantitative cluster selection")
axes[1].legend()
finish_plot("08_kmeans_selection.png")

cluster_profiles = X_train.assign(Cluster=cluster_labels)
numeric_profiles = cluster_profiles.groupby("Cluster")[NUMERIC].agg(["mean", "median"])
categorical_profiles = cluster_profiles.groupby("Cluster")[CATEGORICAL].agg(lambda values: values.mode().iloc[0] if len(values.mode()) else "Missing")
cluster_sizes = cluster_profiles["Cluster"].value_counts().sort_index().rename("Customers")
display(cluster_sizes.to_frame())
display(numeric_profiles.round(2))
display(categorical_profiles)
spending_profiles = pd.crosstab(cluster_profiles["Cluster"], cluster_profiles["Spending_Score"], normalize="index").reindex(columns=["Low", "Average", "High"], fill_value=0)
display(spending_profiles.round(3))

stability = []
for seed in [11, 23, 71]:
    alternate_labels = KMeans(n_clusters=best_k, n_init=15, random_state=seed).fit_predict(cluster_matrix)
    stability.append(adjusted_rand_score(cluster_labels, alternate_labels))
print(f"Selected k={best_k}; mean seed-stability ARI={np.mean(stability):.3f}")
print(f"Descriptive agreement with A–D: ARI={adjusted_rand_score(y_train, cluster_labels):.3f}; "
      f"NMI={normalized_mutual_info_score(y_train, cluster_labels):.3f}")
print("Target agreement is descriptive only; it was not used to choose k.")

pca = PCA(n_components=2, random_state=SEED)
coordinates = pca.fit_transform(cluster_matrix)
sample = np.random.default_rng(SEED).choice(len(X_train), size=min(2500, len(X_train)), replace=False)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.scatterplot(x=coordinates[sample, 0], y=coordinates[sample, 1], hue=cluster_labels[sample].astype(str), palette="tab10", alpha=0.5, s=16, ax=axes[0])
axes[0].set(xlabel="Principal component 1", ylabel="Principal component 2", title=f"K-Means groups (PCA shows {pca.explained_variance_ratio_.sum():.1%} of variance)")
sns.heatmap(spending_profiles, annot=True, fmt=".0%", cmap="Blues", ax=axes[1])
axes[1].set_title("Spending profile within each cluster")
finish_plot("09_cluster_profiles.png")
for cluster_id in cluster_sizes.index:
    mean_age = cluster_profiles.loc[cluster_profiles.Cluster == cluster_id, "Age"].mean()
    dominant_spending = spending_profiles.loc[cluster_id].idxmax()
    display(Markdown(f"* **Cluster {cluster_id}:** {cluster_sizes.loc[cluster_id]:,} customers, "
                     f"mean age {mean_age:.1f}, predominantly **{dominant_spending}** spending. "
                     "This describes the observations; it does not establish purchasing value or a campaign effect."))
""")

md(r"""
## 9. Final supervised evaluation
All model identities, hyperparameters, preprocessing, calibration choice, and the
confidence threshold are now frozen. We evaluate each fitted model on the preserved
20% holdout for the course comparison. **The classifier remains the CV-selected
winner even if another model happens to score higher on this holdout.**

Accuracy, weighted precision/recall/F1, macro F1, balanced accuracy, log loss, and
macro one-vs-rest AUC are reported. Weighted recall equals accuracy for this
single-label multiclass problem, so it is retained for the rubric rather than
presented as independent evidence. Confidence intervals describe sampling
uncertainty and do not correct for prior use of this holdout.
""")

code(r"""
# This is the first use of test labels for performance evaluation in this revision.
test_probabilities = {}
test_predictions = {}
test_records = []
for name, estimator in fitted_models.items():
    assert np.array_equal(estimator.classes_, LABELS)
    probabilities = estimator.predict_proba(X_test)
    predictions = estimator.predict(X_test)
    assert probabilities.shape == (len(X_test), len(CLASS_NAMES))
    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1), 1)
    test_probabilities[name] = probabilities
    test_predictions[name] = predictions
    accuracy = accuracy_score(y_test, predictions)
    low, high = wilson_interval(int(np.sum(predictions == y_test)), len(y_test))
    test_records.append({
        "Model": name, "Test accuracy": accuracy, "Accuracy 95% low": low, "Accuracy 95% high": high,
        "Weighted precision": precision_score(y_test, predictions, average="weighted", zero_division=0),
        "Weighted recall": recall_score(y_test, predictions, average="weighted", zero_division=0),
        "Weighted F1": f1_score(y_test, predictions, average="weighted", zero_division=0),
        "Macro F1": f1_score(y_test, predictions, average="macro", zero_division=0),
        "Balanced accuracy": balanced_accuracy_score(y_test, predictions),
        "Macro OvR AUC": roc_auc_score(y_test, probabilities, multi_class="ovr", average="macro", labels=LABELS),
        "Log loss": log_loss(y_test, probabilities, labels=LABELS),
        "Brier (class sum)": multiclass_brier(y_test, probabilities),
    })
test_results = pd.DataFrame(test_records)
comparison = cv_results.merge(test_results, on="Model", validate="one_to_one")
display(comparison[["Model", "CV accuracy", "CV accuracy SD", "Test accuracy", "Macro F1", "Weighted precision", "Weighted recall", "Weighted F1", "Macro OvR AUC", "Log loss"]].round(4))
winner_test_row = test_results.set_index("Model").loc[winner_name]
original_best_test = test_results.loc[test_results.Model.isin(baseline_specs) & (test_results.Model != "Majority baseline"), "Test accuracy"].max()
print("Frozen CV-selected classifier:", winner_name)
print(f"Its test accuracy: {winner_test_row['Test accuracy']:.2%}; "
      f"95% Wilson interval [{winner_test_row['Accuracy 95% low']:.2%}, {winner_test_row['Accuracy 95% high']:.2%}]")
print(f"Change vs strongest re-run original model: {(winner_test_row['Test accuracy'] - original_best_test) * 100:+.2f} percentage points")
""")

code(r"""
# Accuracy and precision/recall/F1 comparisons required by the course.
ordered = comparison.set_index("Model").loc[cv_results["Model"].tolist()]
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
positions = np.arange(len(ordered))
axes[0].barh(positions - 0.18, ordered["CV accuracy"] * 100, height=0.35, label="Training CV", color="#4e79a7")
axes[0].barh(positions + 0.18, ordered["Test accuracy"] * 100, height=0.35, label="Test", color="#59a14f")
axes[0].set(yticks=positions, yticklabels=ordered.index, xlim=(0, 100), xlabel="Accuracy (%)", title="All supervised models: accuracy")
axes[0].legend()
ordered[["Weighted precision", "Weighted recall", "Weighted F1", "Macro F1"]].plot.barh(ax=axes[1])
axes[1].set(xlim=(0, 1), xlabel="Score", title="All supervised models: precision, recall, and F1")
axes[1].legend(fontsize=8)
finish_plot("10_test_model_comparison.png")

fig, axes = plt.subplots(2, 5, figsize=(20, 8))
for ax, (name, predictions) in zip(axes.flat, test_predictions.items()):
    ConfusionMatrixDisplay.from_predictions(y_test, predictions, labels=LABELS, display_labels=CLASS_NAMES,
                                            cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(name, fontsize=10)
for ax in list(axes.flat)[len(test_predictions):]:
    ax.axis("off")
finish_plot("11_all_confusion_matrices.png")

winner_report = pd.DataFrame(classification_report(y_test, test_predictions[winner_name], labels=LABELS,
                                                  target_names=CLASS_NAMES, output_dict=True, zero_division=0)).T
winner_report.loc["accuracy", ["precision", "recall"]] = np.nan
winner_report.loc["accuracy", "support"] = len(y_test)
display(winner_report.round(4))
""")

code(r"""
# Every model gets an explicitly labelled multiclass ROC/AUC comparison.
y_test_binary = label_binarize(y_test, classes=LABELS)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for name, probabilities in test_probabilities.items():
    fpr, tpr, _ = roc_curve(y_test_binary.ravel(), probabilities.ravel())
    axes[0].plot(fpr, tpr, label=f"{name}: {auc(fpr, tpr):.3f}", linewidth=1.5)
for class_id, class_name in enumerate(CLASS_NAMES):
    fpr, tpr, _ = roc_curve(y_test_binary[:, class_id], test_probabilities[winner_name][:, class_id])
    axes[1].plot(fpr, tpr, label=f"{class_name} vs rest: {auc(fpr, tpr):.3f}")
for ax in axes:
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False positive rate", ylabel="True positive rate")
axes[0].set_title("All models: micro-averaged one-vs-rest ROC")
axes[0].legend(fontsize=7, loc="lower right")
axes[1].set_title(f"CV-selected classifier: per-class ROC")
axes[1].legend(loc="lower right")
finish_plot("12_multiclass_roc.png")
print("Macro OvR AUC for every model is in the comparison table; micro ROC above pools class decisions.")
""")

code(r"""
# Apply the already frozen confidence policy to the holdout once.
policy_test_probabilities = policy_model.predict_proba(X_test)
policy_test = selective_summary(y_test, policy_test_probabilities, FROZEN_THRESHOLD)
policy_test_results = pd.DataFrame([
    {"Partition": "Training OOF (development)", **chosen_policy.to_dict()},
    {"Partition": "Preserved test holdout", **policy_test},
])
display(policy_test_results.round(4))
accepted_test = policy_test_probabilities.max(axis=1) >= FROZEN_THRESHOLD
policy_predictions = policy_test_probabilities.argmax(axis=1)
accepted_mix = pd.crosstab(pd.Series(label_encoder.inverse_transform(y_test), name="Actual category"),
                          pd.Series(accepted_test, name="Accepted"), normalize="index").reindex(CLASS_NAMES).reindex(columns=[False, True], fill_value=0)
display(accepted_mix.rename(columns={False: "Request more information", True: "Accepted"}).round(3))
display(Markdown(
    f"The frozen policy accepts **{policy_test['Coverage']:.1%}** of holdout customers with "
    f"**{policy_test['Accepted accuracy']:.1%}** accuracy among those accepted "
    f"(95% Wilson interval {policy_test['Wilson 95% low']:.1%}–{policy_test['Wilson 95% high']:.1%}). "
    "This does not increase accuracy for all customers: the remaining cases are deferred. "
    "Per-category coverage matters because an apparently strong accepted-case accuracy may mostly reflect easier categories."
))
""")

md(r"""
## 10. Error analysis and explanations
After freezing the models, we inspect the holdout to explain behavior. These
analyses do not feed another round of tuning in this notebook. Permutation
importance measures the drop in predictive score when an original input column
is shuffled; correlated inputs can share importance. Partial dependence averages
model predictions and is **not a causal effect**.
""")

code(r"""
winner_predictions = test_predictions[winner_name]
cm = confusion_matrix(y_test, winner_predictions, labels=LABELS)
cm_normalized = cm / cm.sum(axis=1, keepdims=True)
confusion_pairs = []
for true_id in LABELS:
    for predicted_id in LABELS:
        if true_id != predicted_id:
            confusion_pairs.append({"Actual": CLASS_NAMES[true_id], "Predicted": CLASS_NAMES[predicted_id],
                                    "Errors": int(cm[true_id, predicted_id]),
                                    "Share of actual class": cm_normalized[true_id, predicted_id]})
confusion_pairs = pd.DataFrame(confusion_pairs).sort_values("Errors", ascending=False)
display(confusion_pairs.head(6).round(3))
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm_normalized, annot=True, fmt=".1%", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
ax.set(xlabel="Predicted category", ylabel="Actual category", title="CV-selected model: row-normalized errors")
finish_plot("13_error_analysis.png")

error_examples = X_test.assign(Customer_ID=df.loc[X_test.index, "ID"],
                               Actual=label_encoder.inverse_transform(y_test),
                               Predicted=label_encoder.inverse_transform(winner_predictions),
                               Confidence=test_probabilities[winner_name].max(axis=1))
display(error_examples.loc[error_examples.Actual != error_examples.Predicted].sort_values("Confidence", ascending=False).head(8))

importance = permutation_importance(winner, X_test, y_test, scoring="accuracy", n_repeats=8,
                                    random_state=SEED, n_jobs=1)
importance_results = pd.DataFrame({"Feature": FEATURES, "Mean accuracy drop": importance.importances_mean,
                                    "Permutation SD": importance.importances_std}).sort_values("Mean accuracy drop", ascending=False)
display(importance_results.round(4))
plot_importance = importance_results.sort_values("Mean accuracy drop")
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(plot_importance["Feature"], plot_importance["Mean accuracy drop"], xerr=plot_importance["Permutation SD"], color="#4e79a7", capsize=3)
ax.axvline(0, color="gray", linewidth=1)
ax.set(xlabel="Holdout accuracy decrease after shuffling", title="Original-feature permutation importance (descriptive)")
finish_plot("14_permutation_importance.png")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
pdp_inputs = X_train.astype({column: "float64" for column in NUMERIC})
for ax, class_id in zip(axes, [0, 3]):
    PartialDependenceDisplay.from_estimator(winner, pdp_inputs, ["Age"], target=class_id,
                                            method="brute", grid_resolution=25, ax=ax)
    ax.set_title(f"Age and mean predicted P({CLASS_NAMES[class_id]})")
finish_plot("15_age_partial_dependence.png")

# Descriptive subgroup audit with sample counts; small groups need caution.
subgroup_records = []
for gender, indexes in X_test.groupby("Gender", dropna=False).groups.items():
    positions = np.flatnonzero(X_test.index.isin(indexes))
    local_y = y_test[positions]
    local_pred = winner_predictions[positions]
    correct = int(np.sum(local_y == local_pred))
    low, high = wilson_interval(correct, len(positions))
    subgroup_records.append({"Gender": str(gender), "Customers": len(positions),
                             "Classifier accuracy": correct / len(positions),
                             "95% low": low, "95% high": high,
                             "Policy coverage": float(accepted_test[positions].mean())})
subgroup_results = pd.DataFrame(subgroup_records)
display(subgroup_results.round(4))
print("This small audit does not establish fairness or suitability for consequential decisions.")
""")

md(r"""
### A usable prediction example
The helper below accepts one or more customer records, returns probabilities for
all four classes, the frozen confidence-policy decision, and the independent
K-Means group. A deferred prediction means **request more information / review**,
not that a human reviewer has been shown to improve the result. Missing values
are handled by the fitted pipeline; unseen categories are handled by the encoders.
""")

code(r"""
def predict_customers(records):
    customers = pd.DataFrame(records).copy()
    absent = [column for column in FEATURES if column not in customers]
    if absent:
        raise ValueError(f"Missing input columns: {absent}")
    customers = customers[FEATURES]
    for column in NUMERIC:
        original_values = customers[column].copy()
        customers[column] = pd.to_numeric(customers[column], errors="coerce")
        if (original_values.notna() & customers[column].isna()).any():
            raise ValueError(f"Nonnumeric input in {column}; use a number or a missing value.")
    for column in CATEGORICAL:
        customers[column] = customers[column].astype(object).where(customers[column].notna(), np.nan)
    probabilities = policy_model.predict_proba(customers)
    confidence = probabilities.max(axis=1)
    result = pd.DataFrame(probabilities, columns=[f"P({name})" for name in CLASS_NAMES], index=customers.index)
    result["Predicted category"] = label_encoder.inverse_transform(probabilities.argmax(axis=1))
    result["Confidence"] = confidence
    result["Decision"] = np.where(confidence >= FROZEN_THRESHOLD, "Accept prediction", "Request more information")
    result["Exploratory cluster"] = kmeans_model.predict(cluster_preprocessor.transform(customers))
    return result

display(predict_customers(X_test.head(6)).round(3))
# Interoperability checks use synthetic inputs, not additional tuning.
unseen_example = X_train.head(1).copy()
unseen_example.loc[:, "Profession"] = "Previously unseen profession"
unseen_example.loc[:, "Work_Experience"] = np.nan
unseen_output = predict_customers(unseen_example)
assert np.isfinite(unseen_output[[f"P({c})" for c in CLASS_NAMES]].to_numpy()).all()
assert np.allclose(unseen_output[[f"P({c})" for c in CLASS_NAMES]].sum(axis=1), 1)
print("Prediction helper handles an unseen profession and missing work experience.")
""")

md(r"""
## 11. Conclusions, limitations, and reproducibility
The generated conclusion below uses this run's results, including unsuccessful
experiments. We do not replace measurements with promised accuracy targets.

**Limitations and next work**
* A–D label definitions, data source, collection time, and `Var_1` documentation
  are missing. Obtain these before claiming practical customer-segmentation value.
* Identical observed profiles can have conflicting labels. Additional legitimate
  signals such as purchase frequency or recency could help if collected and
  validated; they are not available in this CSV and are not fabricated here.
* Five-fold tuning and OOF policy selection reuse training data for development.
  Their scores are not fully nested estimates. The holdout was also seen in prior
  project work; a fresh external evaluation is needed for a strong generalization claim.
* Confidence-based deferral trades coverage for accepted-case accuracy and may
  disproportionately defer some categories. It is not an improvement in full-coverage accuracy.
* K-Means is sensitive to distance representation; compare mixed-data clustering
  if the cluster structure becomes a primary research objective.

For the formal PDF report, use the course cover page, contents, and page numbers,
then adapt these numbered sections and exported figures. The notebook itself
cannot guarantee fixed page numbers in every export format.
""")

code(r"""
# A result-grounded conclusion, not a fixed claim written before running.
worst_class = winner_report.loc[CLASS_NAMES, "f1-score"].idxmin()
strongest_feature = importance_results.iloc[0]["Feature"]
display(Markdown(
    f"### Findings from this run\n"
    f"1. **{winner_name}** was selected by training CV "
    f"({cv_results.iloc[0]['CV accuracy']:.2%} accuracy, fold SD {cv_results.iloc[0]['CV accuracy SD']:.2%}). "
    f"Its preserved-holdout accuracy is **{winner_test_row['Test accuracy']:.2%}**, "
    f"with macro F1 **{winner_test_row['Macro F1']:.3f}**.\n"
    f"2. Against the strongest original configuration re-run in this environment, "
    f"the holdout change is **{(winner_test_row['Test accuracy'] - original_best_test) * 100:+.2f} percentage points**. "
    "This is a descriptive paired comparison on a previously seen holdout, not proof of an improvement in the population.\n"
    f"3. **{worst_class}** has the weakest class F1. The error table and feature overlap "
    "identify remaining ambiguity instead of attributing all mistakes to insufficient training.\n"
    f"4. **{strongest_feature}** has the largest measured permutation importance. "
    "Importance describes predictive dependence, not a causal driver of customer behavior.\n"
    f"5. The **{policy_model_name.lower()}** probability model and frozen threshold "
    f"**{FROZEN_THRESHOLD:.3f}** accept **{policy_test['Coverage']:.1%}** of holdout customers "
    f"with **{policy_test['Accepted accuracy']:.1%}** accepted-case accuracy. "
    f"The training 70% policy target was {'met' if policy_target_met else 'not met'}; the test target "
    f"was {'met' if policy_test['Accepted accuracy'] >= TARGET_SELECTIVE_ACCURACY else 'not met'}.\n"
    f"6. Training-only silhouette selection chose **k={best_k}** exploratory clusters. "
    "Their profiles describe customer groups without assuming they are the original A–D labels."
))

# Exports retain predictions and decisions so the numbers can be independently checked.
cv_results.to_csv(OUTPUT_DIR / "cv_model_comparison.csv", index=False)
comparison.to_csv(OUTPUT_DIR / "final_model_comparison.csv", index=False)
ablation_results.to_csv(OUTPUT_DIR / "feature_ablation.csv", index=False)
calibration_results.to_csv(OUTPUT_DIR / "probability_calibration.csv", index=False)
policy_curve.to_csv(OUTPUT_DIR / "training_confidence_curve.csv", index=False)
policy_test_results.to_csv(OUTPUT_DIR / "confidence_policy_evaluation.csv", index=False)
cluster_selection.to_csv(OUTPUT_DIR / "kmeans_selection.csv", index=False)
numeric_profiles.to_csv(OUTPUT_DIR / "cluster_numeric_profiles.csv")
categorical_profiles.to_csv(OUTPUT_DIR / "cluster_categorical_profiles.csv")
importance_results.to_csv(OUTPUT_DIR / "permutation_importance.csv", index=False)
winner_report.to_csv(OUTPUT_DIR / "selected_classifier_report.csv")
confusion_pairs.to_csv(OUTPUT_DIR / "confusion_pairs.csv", index=False)
subgroup_results.to_csv(OUTPUT_DIR / "subgroup_audit.csv", index=False)
pd.DataFrame(training_warning_records).to_csv(OUTPUT_DIR / "training_warnings.csv", index=False)
predictions_export = pd.DataFrame({"Customer_ID": df.loc[X_test.index, "ID"].to_numpy(),
                                   "Actual": label_encoder.inverse_transform(y_test),
                                   "Selected classifier prediction": label_encoder.inverse_transform(winner_predictions),
                                   "Policy prediction": label_encoder.inverse_transform(policy_predictions),
                                   "Policy confidence": policy_test_probabilities.max(axis=1),
                                   "Policy accepted": accepted_test})
for class_id, class_name in enumerate(CLASS_NAMES):
    predictions_export[f"Policy P({class_name})"] = policy_test_probabilities[:, class_id]
predictions_export.to_csv(OUTPUT_DIR / "holdout_predictions.csv", index=False)

manifest = {
    "dataset": DATA_PATH.name, "dataset_sha256": DATA_SHA256, "seed": SEED,
    "train_rows": len(X_train), "test_rows": len(X_test), "cv_folds": CV_FOLDS,
    "search_trials_per_model": SEARCH_TRIALS, "selection_metric": "CV accuracy",
    "selected_classifier": winner_name, "selected_classifier_test_accuracy": float(winner_test_row["Test accuracy"]),
    "strongest_original_rerun_test_accuracy": float(original_best_test),
    "probability_model": policy_model_name, "frozen_confidence_threshold": FROZEN_THRESHOLD,
    "confidence_policy_target_met_in_training": policy_target_met,
    "test_policy": policy_test, "selected_k": best_k,
    "cluster_seed_stability_ari": float(np.mean(stability)), "environment": environment,
    "best_parameters": {name: search.best_params_ for name, search in searches.items()},
    "evaluation_caveat": "The preserved holdout was inspected in earlier project work; this is not a new external test.",
}
(OUTPUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
print(f"Exported tables, figures, predictions, and run manifest to: {OUTPUT_DIR}")
print("All model fits, confidence-threshold decisions, and cluster selection excluded test rows.")
""")

md(r"""
### Course requirement checklist
| Course item | Evidence in this notebook |
|---|---|
| Introduction, problem type, motivation | Opening research question and dataset section |
| Dataset size, feature types, target balance | Schema/count tables and class bar chart |
| Correlation heatmap including inputs/output; relationship EDA | Spearman and mixed-feature Cramér's V heatmaps; target-conditioned plots |
| Missing values, encoding, scaling, with reasons | Preprocessing decision table and fold-fitted pipelines |
| 80/20 stratified train/test split | Reproducible split with row-disjointness checks |
| Neural network and at least two other supervised models | MLP, KNN, decision tree, logistic regression, random forest, boosting |
| Model accuracy, precision, recall comparison | CV/test tables and comparison bar charts |
| Confusion matrices | Matrices for all supervised models and normalized selected-model errors |
| AUC and ROC for every supervised model | Macro OvR AUC table, micro ROC comparison, selected-model per-class ROC |
| K-Means treated as unsupervised learning | Training-only k selection, elbow, silhouette, PCA, profiles, stability |
| Conclusion, challenges, interpretation | Result-generated findings, error analysis, limitations |
| Formal report cover, contents, page numbers | Add to the separate report using the supplied template |

### References
* Supplied **CSE422 Project Guidelines.pdf**, two-page report template.
* Supplied **Customer_Category_Classifier_Dataset.csv**; original provenance not supplied.
* [scikit-learn: common pitfalls and data leakage](https://scikit-learn.org/stable/common_pitfalls.html)
* [RandomizedSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html)
* [MLPClassifier and early stopping](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
* [Native categorical support in histogram boosting](https://scikit-learn.org/stable/auto_examples/ensemble/plot_gradient_boosting_categorical.html)
* [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
* [Clustering evaluation](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation)
* [Permutation importance and its limitations](https://scikit-learn.org/stable/modules/permutation_importance.html)
""")

target = ROOT / "cse422_project.ipynb"
backup = ROOT / "archive" / "cse422_project_original.ipynb"
if target.exists() and not backup.exists():
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target, backup)
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.9"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Built {target.name}: {len(cells)} cells, including {sum(c['cell_type'] == 'code' for c in cells)} executable cells")
