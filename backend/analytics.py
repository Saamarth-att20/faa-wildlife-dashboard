"""
Back-end analytics functions for the Phase 2 learning objectives that the dashboard needs "live".

Every function here is a pure function of a DataFrame (the cleaned strikes table) and plain parameters,
and returns plain Python dicts / lists / arrays. The batch job (backend/extra_pipeline.py) uses them to
write extra_results.json for the report, and the dashboard calls the cheap ones directly from callbacks
so the plots update when a control changes.

Objectives covered here:
  5  statistics and similarity      cov_corr, centroid_distances
  6  time series                    monthly_series, acf_summary, decompose_series
  7  hypothesis testing             ttest, f_test_variance, anova
  8  regression and regularization  fit_regression, vif_table, regression_path
  12 SVD / anomaly detection        svd_summary, outlier_summary
  2  bias and randomization         reporting_bias, split_summary

Author: Saamarth Attray (front end) and Zareena Yussouff (back end)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller, pacf

SEED = 42

# numeric columns that make sense for covariance / correlation / SVD (cost columns are ~98% missing)
STAT_FEATURES = ["HEIGHT", "SPEED", "DISTANCE", "NUM_ENGS", "AC_MASS", "NUM_STRUCK",
                 "INCIDENT_MONTH", "INCIDENT_YEAR"]
SKEWED = ["HEIGHT", "DISTANCE", "NUM_STRUCK", "COST_REPAIRS_INFL_ADJ", "COST_OTHER_INFL_ADJ", "TOTAL_COST"]
DISTANCE_FEATURES = ["HEIGHT", "SPEED", "DISTANCE", "NUM_ENGS", "AC_MASS", "NUM_STRUCK"]
GROUP_LABELS = {"STRIKE_CAUSED_DAMAGE": {0.0: "No damage", 1.0: "Damage"}}


def _log_if_skewed(frame: pd.DataFrame, features) -> pd.DataFrame:
    out = frame[list(features)].astype(float).copy()
    for col in out:
        if col in SKEWED:
            out[col] = np.log1p(out[col])
    return out


def _group_labels(df: pd.DataFrame, group_col: str) -> pd.Series:
    col = df[group_col]
    if group_col in GROUP_LABELS:
        return col.map(GROUP_LABELS[group_col])
    return col.astype("object").where(col.notna(), None).map(lambda v: None if v is None else str(v))


# ================================================================================================
# 5. Statistics and similarity
# ================================================================================================
def cov_corr(df: pd.DataFrame, features, kind: str = "pearson", log: bool = False) -> dict:
    """Covariance or correlation matrix over pairwise-complete rows, plus the pair counts.

    kind: 'covariance' (raw units), 'pearson', 'spearman'.
    log:  apply log1p to the skewed columns first.
    """
    features = list(features)
    data = _log_if_skewed(df, features) if log else df[features].astype(float)
    if kind == "covariance":
        mat = data.cov()
    elif kind == "spearman":
        mat = data.corr(method="spearman")
    else:
        mat = data.corr(method="pearson")
    present = data.notna().astype(int)
    n_pairs = present.T.dot(present)
    return {"features": features, "kind": kind, "log": log, "matrix": mat.to_numpy().tolist(),
            "n_pairs": n_pairs.to_numpy().tolist(), "n_rows_any": int(len(data))}


def strongest_pairs(result: dict, top: int = 5) -> list[dict]:
    """Largest |off-diagonal| entries of a correlation matrix (each pair once)."""
    feats, m = result["features"], np.array(result["matrix"])
    pairs = [(feats[i], feats[j], float(m[i, j])) for i in range(len(feats)) for j in range(i + 1, len(feats))
             if np.isfinite(m[i, j])]
    pairs.sort(key=lambda p: -abs(p[2]))
    return [{"a": a, "b": b, "value": v} for a, b, v in pairs[:top]]


def centroid_distances(df: pd.DataFrame, group_col: str = "SPECIES_GROUP", features=DISTANCE_FEATURES,
                       min_n: int = 200) -> dict:
    """Distance between group centroids in standardized (log-where-skewed) feature space, five metrics."""
    features = list(features)
    sub = df[features + [group_col]].dropna()
    X = _log_if_skewed(sub, features)
    X = (X - X.mean()) / X.std(ddof=0)
    labels = _group_labels(sub, group_col)
    counts = labels.value_counts()
    keep = [g for g in counts.index if counts[g] >= min_n]
    cent = X.groupby(labels.values).mean().loc[keep]
    vi = np.linalg.inv(np.cov(X.to_numpy(), rowvar=False))
    mats = {
        "Euclidean": cdist(cent, cent, "euclidean"),
        "Manhattan": cdist(cent, cent, "cityblock"),
        "Chebyshev": cdist(cent, cent, "chebyshev"),
        "Cosine": cdist(cent, cent, "cosine"),
        "Mahalanobis": cdist(cent, cent, "mahalanobis", VI=vi),
    }
    return {"group_col": group_col, "features": features, "groups": keep, "n": [int(counts[g]) for g in keep],
            "centroids": cent.to_numpy().tolist(), "metrics": {k: v.tolist() for k, v in mats.items()},
            "n_rows": int(len(sub))}


# ================================================================================================
# 6. Time series
# ================================================================================================
SERIES_KINDS = {"strikes": "Strikes per month", "damaging": "Damaging strikes per month",
                "damage_rate": "Damage rate per month"}


def monthly_series(df: pd.DataFrame, kind: str = "strikes", years=(2000, 2024)) -> pd.Series:
    """Monthly series on a complete calendar index (2025 holds only 16 rows, so the default stops at 2024)."""
    d = df[df["INCIDENT_YEAR"].between(years[0], years[1])]
    keys = [d["INCIDENT_YEAR"].astype(int), d["INCIDENT_MONTH"].astype(int)]
    if kind == "strikes":
        s = d.groupby(keys, observed=True).size().astype(float)
    elif kind == "damaging":
        s = d.groupby(keys, observed=True)["STRIKE_CAUSED_DAMAGE"].sum()
    else:
        s = d.groupby(keys, observed=True)["STRIKE_CAUSED_DAMAGE"].mean()
    idx = pd.to_datetime(pd.DataFrame({"year": [k[0] for k in s.index], "month": [k[1] for k in s.index], "day": 1}))
    s = pd.Series(s.to_numpy(dtype=float), index=idx)
    full = pd.date_range(f"{years[0]}-01-01", f"{years[1]}-12-01", freq="MS")
    return s.reindex(full)


TRANSFORMS = {"none": "None", "diff1": "First difference (lag 1)", "diff12": "Seasonal difference (lag 12)",
              "both": "Both (lag 1 then lag 12)"}


def transform_series(s: pd.Series, how: str = "none") -> pd.Series:
    if how in ("diff1", "both"):
        s = s.diff(1)
    if how in ("diff12", "both"):
        s = s.diff(12)
    return s.dropna()


def acf_summary(series: pd.Series, nlags: int = 36, how: str = "none") -> dict:
    """ACF and PACF with the 95% white-noise band, ADF stationarity test and Ljung-Box test."""
    s = transform_series(series.interpolate(limit_direction="both"), how)
    n = len(s)
    nlags = int(max(2, min(nlags, n // 2 - 1)))
    a = acf(s, nlags=nlags, fft=True)
    p = pacf(s, nlags=nlags, method="ywm")
    try:
        adf = adfuller(s, autolag="AIC", result_object=False)
    except TypeError:  # older statsmodels
        adf = adfuller(s, autolag="AIC")
    lb = acorr_ljungbox(s, lags=[min(12, nlags), nlags])
    return {
        "n": int(n), "nlags": nlags, "transform": how, "band": float(1.96 / np.sqrt(n)),
        "acf": a.tolist(), "pacf": p.tolist(),
        "adf": {"statistic": float(adf[0]), "p_value": float(adf[1]), "used_lag": int(adf[2]),
                "critical_5pct": float(adf[4]["5%"]), "stationary_at_5pct": bool(adf[1] < 0.05)},
        "ljung_box": [{"lag": int(l), "statistic": float(r.lb_stat), "p_value": float(r.lb_pvalue)}
                      for l, r in zip(lb.index, lb.itertuples())],
        "dates": [d.strftime("%Y-%m") for d in s.index], "values": s.to_numpy(dtype=float).tolist(),
    }


def decompose_series(series: pd.Series, model: str = "additive") -> dict:
    res = seasonal_decompose(series.interpolate(limit_direction="both"), model=model, period=12)
    clean = lambda x: [None if not np.isfinite(v) else float(v) for v in x]
    seasonal_one_year = clean(res.seasonal.iloc[:12])
    return {"model": model, "dates": [d.strftime("%Y-%m") for d in series.index],
            "observed": clean(res.observed), "trend": clean(res.trend), "seasonal": clean(res.seasonal),
            "resid": clean(res.resid), "seasonal_pattern": seasonal_one_year,
            "seasonal_strength": float(max(0.0, 1 - np.nanvar(res.resid) / np.nanvar(res.resid + res.seasonal)))}


# ================================================================================================
# 7. Hypothesis testing
# ================================================================================================
def _two_groups(df, feature, group_col, a, b, log):
    sub = df[[feature, group_col]].dropna()
    labels = _group_labels(sub, group_col)
    x = sub[feature].astype(float)
    if log and feature in SKEWED:
        x = np.log1p(x)
    return x[labels == a].to_numpy(), x[labels == b].to_numpy()


def ttest(df, feature, group_col, a, b, log=False, equal_var=False, alpha=0.05) -> dict:
    """Two-sample t-test of equal means (Welch by default)."""
    xa, xb = _two_groups(df, feature, group_col, a, b, log)
    if len(xa) < 3 or len(xb) < 3:
        return {"error": "Not enough observations in one of the groups."}
    t, p = stats.ttest_ind(xa, xb, equal_var=equal_var)
    va, vb, na, nb = xa.var(ddof=1), xb.var(ddof=1), len(xa), len(xb)
    if equal_var:
        dof = na + nb - 2
        se = np.sqrt(((na - 1) * va + (nb - 1) * vb) / dof * (1 / na + 1 / nb))
    else:
        se = np.sqrt(va / na + vb / nb)
        dof = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    diff = xa.mean() - xb.mean()
    crit = stats.t.ppf(1 - alpha / 2, dof)
    pooled_sd = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    return {
        "test": "Two-sample t-test" + ("" if equal_var else " (Welch)"), "feature": feature, "log": bool(log),
        "group_col": group_col, "a": a, "b": b, "alpha": alpha,
        "h0": f"mean {feature}{' (log1p)' if log else ''} is the same for {a} and {b}",
        "h1": "the means differ (two-sided)",
        "n_a": int(na), "n_b": int(nb), "mean_a": float(xa.mean()), "mean_b": float(xb.mean()),
        "sd_a": float(np.sqrt(va)), "sd_b": float(np.sqrt(vb)), "diff": float(diff),
        "ci_low": float(diff - crit * se), "ci_high": float(diff + crit * se),
        "statistic": float(t), "dof": float(dof), "p_value": float(p), "cohens_d": float(diff / pooled_sd),
        "reject_h0": bool(p < alpha),
    }


def f_test_variance(df, feature, group_col, a, b, log=False, alpha=0.05) -> dict:
    """F-test of equal variances: F = var(a) / var(b), two-sided p-value from the F distribution."""
    xa, xb = _two_groups(df, feature, group_col, a, b, log)
    if len(xa) < 3 or len(xb) < 3:
        return {"error": "Not enough observations in one of the groups."}
    va, vb = xa.var(ddof=1), xb.var(ddof=1)
    f = va / vb
    dfn, dfd = len(xa) - 1, len(xb) - 1
    p = float(2 * min(stats.f.cdf(f, dfn, dfd), stats.f.sf(f, dfn, dfd)))
    return {
        "test": "F-test for equal variances", "feature": feature, "log": bool(log), "group_col": group_col,
        "a": a, "b": b, "alpha": alpha,
        "h0": f"variance of {feature}{' (log1p)' if log else ''} is the same for {a} and {b}",
        "h1": "the variances differ (two-sided)", "var_a": float(va), "var_b": float(vb),
        "dfn": int(dfn), "dfd": int(dfd), "statistic": float(f), "p_value": p,
        "reject_h0": bool(p < alpha),
    }


def anova(df, feature, group_col, groups, log=False, alpha=0.05, min_n: int = 5) -> dict:
    """One-way ANOVA F-test: are the means of `feature` equal across all the listed groups?"""
    sub = df[[feature, group_col]].dropna()
    labels = _group_labels(sub, group_col)
    x = sub[feature].astype(float)
    if log and feature in SKEWED:
        x = np.log1p(x)
    samples = {g: x[labels == g].to_numpy() for g in groups}
    samples = {g: v for g, v in samples.items() if len(v) >= min_n}
    if len(samples) < 2:
        return {"error": "Pick at least two groups with enough observations."}
    f, p = stats.f_oneway(*samples.values())
    grand = np.concatenate(list(samples.values())).mean()
    ss_b = sum(len(v) * (v.mean() - grand) ** 2 for v in samples.values())
    ss_t = sum(((v - grand) ** 2).sum() for v in samples.values())
    return {
        "test": "One-way ANOVA (F-test)", "feature": feature, "log": bool(log), "group_col": group_col,
        "alpha": alpha, "h0": f"all group means of {feature}{' (log1p)' if log else ''} are equal",
        "h1": "at least one group mean differs", "statistic": float(f), "p_value": float(p),
        "dfn": len(samples) - 1, "dfd": int(sum(len(v) for v in samples.values()) - len(samples)),
        "eta_squared": float(ss_b / ss_t), "reject_h0": bool(p < alpha),
        "groups": [{"group": g, "n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1))}
                   for g, v in samples.items()],
    }


# ================================================================================================
# 8. Regression and regularization
# ================================================================================================
REG_TARGETS = {"HEIGHT": "log(1 + height in ft)", "SPEED": "speed in knots", "DISTANCE": "log(1 + distance in nm)"}
REG_PREDICTORS = ["HEIGHT", "SPEED", "DISTANCE", "NUM_ENGS", "AC_MASS", "NUM_STRUCK", "INCIDENT_MONTH", "INCIDENT_YEAR"]
REG_MODELS = {"ols": "OLS (no penalty)", "ridge": "Ridge (L2)", "lasso": "Lasso (L1)", "enet": "Elastic net (L1 + L2)"}


def regression_matrix(df: pd.DataFrame, target: str, max_rows: int = 30_000):
    feats = [f for f in REG_PREDICTORS if f != target]
    sub = df[[target] + feats].dropna()
    if len(sub) > max_rows:
        sub = sub.sample(max_rows, random_state=SEED)
    X = _log_if_skewed(sub, feats)
    y = sub[target].astype(float)
    if target in SKEWED:
        y = np.log1p(y)
    return X, y.to_numpy(), feats


def _make_model(method: str, alpha: float, l1_ratio: float):
    if method == "ridge":
        return Ridge(alpha=alpha)
    if method == "lasso":
        return Lasso(alpha=alpha, max_iter=5000)
    if method == "enet":
        return ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000)
    return LinearRegression()


def fit_regression(df, target: str, method: str = "ols", alpha: float = 0.1, l1_ratio: float = 0.5,
                   test_size: float = 0.2) -> dict:
    X, y, feats = regression_matrix(df, target)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, shuffle=True, random_state=SEED)
    sc = StandardScaler().fit(X_tr)
    model = _make_model(method, alpha, l1_ratio).fit(sc.transform(X_tr), y_tr)
    pred_tr, pred_te = model.predict(sc.transform(X_tr)), model.predict(sc.transform(X_te))
    return {
        "target": target, "target_label": REG_TARGETS[target], "method": method, "alpha": float(alpha),
        "l1_ratio": float(l1_ratio), "features": feats, "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "coefficients": [float(c) for c in model.coef_], "intercept": float(model.intercept_),
        "n_zero": int(np.sum(np.abs(model.coef_) < 1e-10)),
        "r2_train": float(r2_score(y_tr, pred_tr)), "r2_test": float(r2_score(y_te, pred_te)),
        "rmse_test": float(np.sqrt(mean_squared_error(y_te, pred_te))),
        "y_test": [float(v) for v in y_te[:1500]], "pred_test": [float(v) for v in pred_te[:1500]],
    }


def vif_table(df, target: str) -> dict:
    """Variance inflation factor per predictor (rule of thumb: > 5 worth a look, > 10 serious)."""
    X, _, feats = regression_matrix(df, target)
    Z = (X - X.mean()) / X.std(ddof=0)
    Z.insert(0, "const", 1.0)
    vifs = [float(variance_inflation_factor(Z.to_numpy(), i)) for i in range(1, Z.shape[1])]
    return {"target": target, "features": feats, "vif": vifs}


def regression_path(df, target: str, method: str = "lasso", l1_ratio: float = 0.5, n_alphas: int = 25) -> dict:
    """Coefficients and test RMSE over a log grid of penalty strengths."""
    X, y, feats = regression_matrix(df, target, max_rows=20_000)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=SEED)
    sc = StandardScaler().fit(X_tr)
    A, B = sc.transform(X_tr), sc.transform(X_te)
    alphas = np.logspace(-4, 1, n_alphas)
    coefs, rmse = [], []
    for a in alphas:
        m = _make_model(method, float(a), l1_ratio).fit(A, y_tr)
        coefs.append([float(c) for c in m.coef_])
        rmse.append(float(np.sqrt(mean_squared_error(y_te, m.predict(B)))))
    best = int(np.argmin(rmse))
    return {"alphas": alphas.tolist(), "features": feats, "coefs": coefs, "rmse_test": rmse,
            "best_alpha": float(alphas[best]), "method": method}


# ================================================================================================
# 12. SVD and outliers
# ================================================================================================
def svd_summary(df: pd.DataFrame, features, scale: bool = True) -> dict:
    """SVD of the centered (and optionally standardized) data matrix: singular values, explained
    variance, condition number."""
    features = list(features)
    X = _log_if_skewed(df[features].dropna(), features)
    X = X - X.mean()
    if scale:
        X = X / X.std(ddof=0)
    u, s, vt = np.linalg.svd(X.to_numpy(), full_matrices=False)
    var = s ** 2
    return {
        "features": features, "scale": scale, "n_rows": int(len(X)),
        "singular_values": s.tolist(), "explained_variance_ratio": (var / var.sum()).tolist(),
        "cumulative_variance": np.cumsum(var / var.sum()).tolist(),
        "condition_number": float(s.max() / s.min()), "condition_number_gram": float((s.max() / s.min()) ** 2),
        "right_singular_vectors": vt.tolist(), "rank": int(np.sum(s > 1e-10 * s.max())),
    }


def outlier_summary(series: pd.Series, method: str = "iqr", k: float = 1.5, z: float = 3.0, log: bool = False) -> dict:
    s = series.dropna().astype(float)
    if log:
        s = np.log1p(s)
    if method == "z":
        lo, hi = s.mean() - z * s.std(), s.mean() + z * s.std()
    else:
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    mask = (s < lo) | (s > hi)
    kept = s[~mask]
    desc = lambda v: {"n": int(len(v)), "mean": float(v.mean()), "median": float(v.median()), "std": float(v.std()),
                      "min": float(v.min()), "max": float(v.max()), "skew": float(stats.skew(v))}
    return {"method": method, "k": k, "z": z, "log": log, "lower": float(lo), "upper": float(hi),
            "n_outliers": int(mask.sum()), "share_outliers": float(mask.mean()),
            "before": desc(s), "after": desc(kept) if len(kept) else None}


# ================================================================================================
# 2. Bias and randomization
# ================================================================================================
def reporting_bias(df: pd.DataFrame) -> dict:
    """How reporting changes over time: the data are voluntary reports, so what is missing is not random."""
    d = df[df["INCIDENT_YEAR"].between(2000, 2024)]
    g = d.groupby("INCIDENT_YEAR", observed=True)
    out = pd.DataFrame({
        "n": g.size(),
        "outcome_reported": g["STRIKE_CAUSED_DAMAGE"].count() / g.size(),
        "height_reported": g["HEIGHT"].count() / g.size(),
        "speed_reported": g["SPEED"].count() / g.size(),
        "phase_reported": g["PHASE_OF_FLIGHT"].count() / g.size(),
        "damage_rate_known": g["STRIKE_CAUSED_DAMAGE"].mean(),
    })
    unk = d[d["STRIKE_CAUSED_DAMAGE"].isna()]
    return {"years": [int(y) for y in out.index],
            **{c: [None if not np.isfinite(v) else float(v) for v in out[c]] for c in out.columns},
            "unknown_outcome_share": float(len(unk) / len(d)),
            "state_missing_share": float(d["STATE"].isna().mean())}


def split_summary(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42, stratify: bool = True,
                  shuffle: bool = True) -> dict:
    """Shuffle + split strikes with a known outcome and check that the two parts look alike."""
    known = df.dropna(subset=["STRIKE_CAUSED_DAMAGE"])
    known = known.sort_values(["INCIDENT_YEAR", "INCIDENT_MONTH"], kind="stable")  # chronological order
    y = known["STRIKE_CAUSED_DAMAGE"].to_numpy()
    idx = np.arange(len(known))
    tr, te = train_test_split(idx, test_size=test_size, shuffle=shuffle, random_state=seed if shuffle else None,
                              stratify=y if (stratify and shuffle) else None)
    out = {"test_size": test_size, "seed": seed, "stratify": bool(stratify and shuffle), "shuffle": shuffle,
           "n_train": int(len(tr)), "n_test": int(len(te)),
           "damage_rate_train": float(y[tr].mean()), "damage_rate_test": float(y[te].mean()),
           "year_mean_train": float(known["INCIDENT_YEAR"].to_numpy()[tr].mean()),
           "year_mean_test": float(known["INCIDENT_YEAR"].to_numpy()[te].mean())}
    h = known["HEIGHT"].to_numpy()
    a, b = h[tr][~np.isnan(h[tr])], h[te][~np.isnan(h[te])]
    if len(a) > 10 and len(b) > 10:
        ks = stats.ks_2samp(a, b)
        out["ks_height"] = {"statistic": float(ks.statistic), "p_value": float(ks.pvalue)}
    return out
