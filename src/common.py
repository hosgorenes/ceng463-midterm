"""Shared utilities for the CENG 463 take-home midterm.

Everything that must be identical across notebooks lives here:
random seed, data loading, the fixed train/validation/test partitions,
leakage-safe preprocessing pipelines, evaluation helpers and
functions that save tables (.csv + .tex) and figures (.pdf + .png).

Protocol (applies to every notebook):
  * partitions are created once, from a fixed seed, BEFORE any transformation is fitted;
  * every transformation lives inside an sklearn Pipeline, so it is fitted on the
    training data only (on the training fold during cross-validation);
  * hyperparameters are chosen by stratified 5-fold CV on the training split;
  * the validation split is used for diagnostics (curves, error analysis,
    robustness, bootstrap) and never for fitting transformations;
  * the test split is only returned when `include_test=True`, which is used
    exclusively in the final, one-shot evaluation cells.
"""
from __future__ import annotations

import io
import json
import os
import platform
import sys
import time
import urllib.request
import warnings
import zipfile
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, KBinsDiscretizer,
                                   OneHotEncoder, OrdinalEncoder, StandardScaler)
from sklearn.utils.class_weight import compute_sample_weight

# --------------------------------------------------------------------------------------
# Global configuration
# --------------------------------------------------------------------------------------
SEED = 42
N_FOLDS = 5
SELECTION_METRIC = "f1_macro"          # metric used to choose hyperparameters (classification)
N_JOBS = 2  # bounded parallelism for memory-limited reproducible runs

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
TABLE_DIR = RESULTS_DIR / "tables"
FIG_DIR = RESULTS_DIR / "figures"
MODEL_DIR = RESULTS_DIR / "models"
for _d in (DATA_DIR, TABLE_DIR, FIG_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

CV = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
CV_REG = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

# --------------------------------------------------------------------------------------
# Plot style (colour-blind-checked categorical order, light print surface)
# --------------------------------------------------------------------------------------
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "div_blue_orange", ["#1b64be", "#84b9f3", "#efefef", "#f6a57c", "#c4501a"])


def set_plot_style():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200,
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#191919",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.6,
        "xtick.color": "#666666", "ytick.color": "#666666",
        "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 5,
    })


set_plot_style()
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.preprocessing._discretization")
warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------------------
# Saving helpers
# --------------------------------------------------------------------------------------
_LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                  "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}"}


def _tex_escape(s) -> str:
    return "".join(_LATEX_SPECIAL.get(ch, ch) for ch in str(s))


def _fmt(v, digits):
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return f"{v:,}".replace(",", "{,}")
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "--"
        if abs(v) >= 1e5 or (v != 0 and abs(v) < 10 ** (-digits)):
            return f"{v:.{digits}g}"
        return f"{v:.{digits}f}"
    return _tex_escape(v)


def save_table(df: pd.DataFrame, name: str, digits: int = 4, index: bool = False) -> pd.DataFrame:
    """Save a table as CSV and as a booktabs LaTeX tabular (no float, no caption)."""
    df.to_csv(TABLE_DIR / f"{name}.csv", index=index)
    d = df.reset_index() if index else df
    cols = list(d.columns)

    def _align(c):
        if pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c]):
            return "r"
        longest = d[c].astype(str).str.len().max() if len(d) else 0
        return r">{\raggedright\arraybackslash}p{5.5cm}" if longest > 45 else "l"

    align = "".join(_align(c) for c in cols)
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join(_tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    for _, row in d.iterrows():
        lines.append(" & ".join(_fmt(v, digits) for v in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLE_DIR / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return df


def save_fig(fig, name: str):
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")


def save_json(obj, name: str):
    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    (MODEL_DIR / f"{name}.json").write_text(json.dumps(obj, indent=2, default=_default), encoding="utf-8")


def load_json(name: str):
    return json.loads((MODEL_DIR / f"{name}.json").read_text(encoding="utf-8"))


@contextmanager
def timer(store: dict | None = None, key: str = "seconds"):
    t0 = time.perf_counter()
    yield
    if store is not None:
        store[key] = time.perf_counter() - t0


def environment_summary() -> pd.DataFrame:
    """Hardware/software summary, saved to results/tables/environment.{csv,tex}."""
    import matplotlib
    import scipy
    from importlib.metadata import version
    try:
        ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3
    except (ValueError, OSError, AttributeError):
        ram_gb = float("nan")
    cgroup_limit_gb = float("nan")
    try:
        raw_limit = Path("/sys/fs/cgroup/memory.max").read_text(encoding="utf-8").strip()
        if raw_limit != "max":
            cgroup_limit_gb = int(raw_limit) / 1024 ** 3
    except (OSError, ValueError):
        pass
    rows = [
        ("Python", sys.version.split()[0]),
        ("OS / platform", platform.platform()),
        ("Processor", platform.processor() or platform.machine()),
        ("Logical CPU cores", str(os.cpu_count())),
        ("Host RAM (GB)", f"{ram_gb:.1f}"),
        ("Container memory limit (GB)", f"{cgroup_limit_gb:.1f}" if np.isfinite(cgroup_limit_gb) else "not reported"),
        ("Configured parallel jobs", str(N_JOBS)),
        ("numpy", np.__version__), ("pandas", pd.__version__),
        ("scikit-learn", sklearn.__version__), ("scipy", scipy.__version__),
        ("matplotlib", matplotlib.__version__),
        ("joblib", version("joblib")),
        ("notebook", version("notebook")),
        ("nbconvert", version("nbconvert")),
        ("ipykernel", version("ipykernel")),
        ("Random seed", str(SEED)), ("CV folds", str(N_FOLDS)),
    ]
    df = pd.DataFrame(rows, columns=["Item", "Value"])
    save_table(df, "environment")
    return df


# --------------------------------------------------------------------------------------
# Bank Marketing (classification; Questions 1, 2, 4, 5)
# --------------------------------------------------------------------------------------
BANK_FILE = DATA_DIR / "bank-additional-full.csv"
BANK_UCI_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
BANK_EXPECTED_SHAPE = (41188, 21)
BANK_EXPECTED_POSITIVES = 4640

BANK_TARGET = "y"
BANK_LEAKY = ["duration"]            # only known after the call ends -> excluded from valid models
BANK_NUM = ["age", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx",
            "cons.conf.idx", "euribor3m", "nr.employed"]
BANK_CAT = ["job", "marital", "education", "default", "housing", "loan", "contact",
            "month", "day_of_week", "poutcome"]
PDAYS_SENTINEL = 999                 # "not previously contacted"
BANK_NUM_PREP = BANK_NUM + ["prev_contacted"]   # numeric columns after PdaysTransformer


def _download(url: str, timeout: int = 60) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def ensure_bank_file() -> Path:
    """Download bank-additional-full.csv from the official UCI archive if the file is missing."""
    if BANK_FILE.exists():
        return BANK_FILE
    try:
        outer = zipfile.ZipFile(io.BytesIO(_download(BANK_UCI_URL)))
        inner_name = next(n for n in outer.namelist()
                          if n.endswith("bank-additional.zip") and "__MACOSX" not in n)
        inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
        member = next(n for n in inner.namelist()
                      if n.endswith("bank-additional-full.csv") and "__MACOSX" not in n)
        BANK_FILE.write_bytes(inner.read(member))
        print("Downloaded bank-additional-full.csv from the UCI repository.")
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Could not download the official bank-additional-full.csv from UCI. "
            "Keep the supplied data/bank-additional-full.csv in the project archive."
        ) from exc
    return BANK_FILE


def load_bank_raw() -> pd.DataFrame:
    """Raw file exactly as distributed (duplicates and the leaky column still present)."""
    df = pd.read_csv(ensure_bank_file(), sep=";")
    assert df.shape == BANK_EXPECTED_SHAPE, f"unexpected shape {df.shape}"
    assert (df[BANK_TARGET] == "yes").sum() == BANK_EXPECTED_POSITIVES, "unexpected class counts"
    for c in BANK_CAT + [BANK_TARGET]:
        df[c] = df[c].astype(object)
    return df


def load_bank_clean(keep_leaky: bool = False):
    """Drop exact duplicate rows (before splitting) and return X, y (y: 1 = subscribed)."""
    df = load_bank_raw().drop_duplicates().reset_index(drop=True)
    y = (df[BANK_TARGET] == "yes").astype(int).rename("y")
    X = df.drop(columns=[BANK_TARGET])
    if not keep_leaky:
        X = X.drop(columns=BANK_LEAKY)
    return X, y


def split_three_way(X, y, stratify: bool = True, seed: int = SEED,
                    test_size: float = 0.20, val_size: float = 0.20):
    """60/20/20 split. Row assignment depends only on (n, y, seed), not on the columns of X."""
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y if stratify else None, random_state=seed)
    rel_val = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=rel_val, stratify=y_tmp if stratify else None, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test


def bank_splits(include_test: bool = False, keep_leaky: bool = False) -> dict:
    X, y = load_bank_clean(keep_leaky=keep_leaky)
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_three_way(X, y, stratify=True)
    out = {"X_train": X_tr, "y_train": y_tr, "X_val": X_va, "y_val": y_va}
    if include_test:
        out.update({"X_test": X_te, "y_test": y_te})
    return out


class PdaysTransformer(TransformerMixin, BaseEstimator):
    """Stateless feature fix: pdays == 999 means 'never contacted'.

    Replaces the sentinel by NaN (later imputed from the training data) and adds an
    explicit indicator `prev_contacted`. No statistics are learned, so it cannot leak.
    """

    def __init__(self, col: str = "pdays", sentinel: int = PDAYS_SENTINEL):
        self.col = col
        self.sentinel = sentinel

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        p = X[self.col].astype(float)
        X["prev_contacted"] = np.where(p.isna(), np.nan, (p != self.sentinel).astype(float))
        X[self.col] = p.where(p != self.sentinel)
        return X


def _ordinal_encoder():
    return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)


def _kbins(n_bins: int):
    kw = dict(n_bins=n_bins, encode="ordinal", strategy="quantile")
    if "quantile_method" in KBinsDiscretizer().get_params():
        kw["quantile_method"] = "averaged_inverted_cdf"
    return KBinsDiscretizer(**kw)


def _shift_plus_one(X):
    # unknown category (-1) -> 0, known categories -> 1..k (CategoricalNB needs indices >= 0)
    return np.asarray(X, dtype=float) + 1.0


def make_preprocessor(kind: str, num_cols, cat_cols, n_bins: int = 5, scale: bool = True) -> ColumnTransformer:
    """Leakage-safe column preprocessing, one variant per model family.

    linear      : median imputation + standardisation; most-frequent imputation + one-hot
                  (unknown categories ignored).  -> logistic regression, k-NN, Gaussian NB
    tree        : median imputation, ordinal codes, no scaling (trees are scale invariant)
    categorical : quantile binning of numerics + ordinal codes shifted to >= 0 -> CategoricalNB
    """
    cat_impute = ("impute", SimpleImputer(strategy="most_frequent"))
    if kind == "linear":
        num = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler() if scale else "passthrough")])
        cat = Pipeline([cat_impute, ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    elif kind == "tree":
        num = Pipeline([("impute", SimpleImputer(strategy="median"))])
        cat = Pipeline([cat_impute, ("ordinal", _ordinal_encoder())])
    elif kind == "categorical":
        num = Pipeline([("impute", SimpleImputer(strategy="median")), ("bin", _kbins(n_bins))])
        cat = Pipeline([cat_impute, ("ordinal", _ordinal_encoder()),
                        ("shift", FunctionTransformer(_shift_plus_one))])
    else:
        raise ValueError(kind)
    return ColumnTransformer([("num", num, list(num_cols)), ("cat", cat, list(cat_cols))],
                             verbose_feature_names_out=False)


def bank_preprocessor(kind: str = "linear", n_bins: int = 5, scale: bool = True,
                      num_cols=None, cat_cols=None) -> ColumnTransformer:
    return make_preprocessor(kind, BANK_NUM_PREP if num_cols is None else num_cols,
                             BANK_CAT if cat_cols is None else cat_cols, n_bins=n_bins, scale=scale)


def bank_pipeline(model, kind: str = "linear", n_bins: int = 5, scale: bool = True) -> Pipeline:
    """Full leakage-safe pipeline for the bank data: pdays fix -> column prep -> model."""
    return Pipeline([("pdays", PdaysTransformer()),
                     ("prep", bank_preprocessor(kind, n_bins=n_bins, scale=scale)),
                     ("clf", model)])


class OverSampledClassifier(ClassifierMixin, BaseEstimator):
    """Random oversampling of minority class(es), applied ONLY to the data given to fit().

    Placed as the last pipeline step, it therefore resamples the (preprocessed) training
    fold only; validation/test rows are never duplicated.
    ratio = target minority size as a fraction of the majority size (1.0 = fully balanced).
    """

    def __init__(self, estimator=None, ratio: float = 1.0, random_state: int = SEED):
        self.estimator = estimator
        self.ratio = ratio
        self.random_state = random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        X = np.asarray(X)
        y = np.asarray(y)
        classes, counts = np.unique(y, return_counts=True)
        n_max = counts.max()
        idx = [np.arange(len(y))]
        for c, n in zip(classes, counts):
            target = max(n, int(round(n_max * self.ratio)))
            if target > n:
                idx.append(rng.choice(np.flatnonzero(y == c), size=target - n, replace=True))
        idx = np.concatenate(idx)
        self.estimator_ = clone(self.estimator).fit(X[idx], y[idx])
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(np.asarray(X))

    def predict_proba(self, X):
        return self.estimator_.predict_proba(np.asarray(X))


class SampleWeightedClassifier(ClassifierMixin, BaseEstimator):
    """Class weighting for estimators that only accept `sample_weight` (AdaBoost, gradient boosting).

    class_weight=None -> unweighted fit; "balanced" -> weights n / (k * n_class) computed on the
    data given to fit() (the training fold), exactly like `class_weight="balanced"` elsewhere.
    """

    def __init__(self, estimator=None, class_weight=None):
        self.estimator = estimator
        self.class_weight = class_weight

    def fit(self, X, y):
        sw = None if self.class_weight is None else compute_sample_weight(self.class_weight, y)
        self.estimator_ = clone(self.estimator).fit(X, y, sample_weight=sw)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    @property
    def feature_importances_(self):
        return self.estimator_.feature_importances_


# --------------------------------------------------------------------------------------
# Hyperparameter search (identical protocol for every classifier)
# --------------------------------------------------------------------------------------
CLF_SCORING = {"f1_macro": "f1_macro", "roc_auc": "roc_auc", "pr_auc": "average_precision",
               "accuracy": "accuracy"}


def _short(v):
    if isinstance(v, BaseEstimator):
        return type(v).__name__
    return v


def tune_classifier(pipe, grid, X, y, name: str, n_jobs: int = N_JOBS, return_train_score: bool = True):
    """GridSearchCV with the shared folds; refit on the full training split by macro-F1.

    Saves the complete grid (results/tables/<name>_cv_results.csv) and returns (search, tidy results).
    """
    gs = GridSearchCV(pipe, grid, scoring=CLF_SCORING, refit=SELECTION_METRIC, cv=CV,
                      n_jobs=n_jobs, return_train_score=return_train_score)
    t0 = time.perf_counter()
    gs.fit(X, y)
    gs.search_seconds_ = time.perf_counter() - t0
    res = pd.DataFrame(gs.cv_results_)
    pcols = [c for c in res.columns if c.startswith("param_")]
    tidy = res[pcols].map(_short) if hasattr(res, "map") else res[pcols].applymap(_short)
    tidy.columns = [c.replace("param_", "") for c in pcols]
    for m in CLF_SCORING:
        tidy[f"cv_{m}"] = res[f"mean_test_{m}"]
        tidy[f"cv_{m}_sd"] = res[f"std_test_{m}"]
    tidy["train_f1_macro"] = res["mean_train_f1_macro"] if return_train_score else np.nan
    tidy["rank"] = res[f"rank_test_{SELECTION_METRIC}"]
    tidy = tidy.sort_values("rank").reset_index(drop=True)
    tidy.to_csv(TABLE_DIR / f"{name}_cv_results.csv", index=False)
    return gs, tidy


def grid_rows(model_name: str, grid) -> list[dict]:
    """Rows (model, hyperparameter, values) describing a search space, for the report."""
    grids = grid if isinstance(grid, list) else [grid]
    rows = []
    for g in grids:
        for k, vals in g.items():
            vals = [_short(v) for v in vals]
            rows.append({"model": model_name, "hyperparameter": k.replace("clf__", "").replace("estimator__", ""),
                         "values": ", ".join(map(str, vals))})
    return rows


def save_model(model, name: str):
    import joblib
    joblib.dump(model, MODEL_DIR / f"{name}.joblib")


def load_model(name: str):
    import joblib
    return joblib.load(MODEL_DIR / f"{name}.joblib")


# --------------------------------------------------------------------------------------
# California Housing (regression; Question 3)
# --------------------------------------------------------------------------------------
HOUSING_FILE = DATA_DIR / "housing.csv"
HOUSING_URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
HOUSING_TARGET = "median_house_value"
HOUSING_NUM = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms",
               "population", "households", "median_income"]
HOUSING_CAT = ["ocean_proximity"]
HOUSING_CAP = 500001                 # the target is right-censored at this value


def load_housing() -> pd.DataFrame:
    if not HOUSING_FILE.exists():
        HOUSING_FILE.write_bytes(_download(HOUSING_URL))
    df = pd.read_csv(HOUSING_FILE)
    assert df.shape == (20640, 10), f"unexpected shape {df.shape}"
    df["ocean_proximity"] = df["ocean_proximity"].astype(object)
    return df


def housing_splits(include_test: bool = False) -> dict:
    df = load_housing()
    y = df[HOUSING_TARGET].astype(float)
    X = df.drop(columns=[HOUSING_TARGET])
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_three_way(X, y, stratify=False)
    out = {"X_train": X_tr, "y_train": y_tr, "X_val": X_va, "y_val": y_va}
    if include_test:
        out.update({"X_test": X_te, "y_test": y_te})
    return out


def housing_preprocessor(scale: bool = True) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", Pipeline(num_steps), HOUSING_NUM), ("cat", cat, HOUSING_CAT)],
                             verbose_feature_names_out=False)


# --------------------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------------------
def positive_scores(model, X) -> np.ndarray:
    """Continuous score for the positive class (probability if available)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def clf_metrics(y_true, y_pred, y_score=None) -> dict:
    out = {"accuracy": accuracy_score(y_true, y_pred),
           "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
           "f1_pos": f1_score(y_true, y_pred, pos_label=1, zero_division=0)}
    if y_score is not None:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    return out


def reg_metrics(y_true, y_pred) -> dict:
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": r2_score(y_true, y_pred)}


def describe_params(params: dict) -> str:
    """Readable one-line description of a GridSearchCV best_params_ dict."""
    parts = []
    for k, v in params.items():
        if isinstance(v, ColumnTransformer):
            continue                      # the representation is implied by the estimator / its parameters
        if isinstance(v, BaseEstimator):
            v = type(v).__name__
        parts.append(f"{k.replace('clf__', '').replace('prep__', '')}={v}")
    return ", ".join(parts)
