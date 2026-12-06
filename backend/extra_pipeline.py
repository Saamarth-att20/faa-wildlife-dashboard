"""
Heavy back-end computations for the objectives that need model fitting on the full data:

  10 classification (KNN, decision tree, Naive Bayes, LDA - compared on one split)
   9 model evaluation (5-fold cross-validation, ROC / AUC, confusion matrices at any threshold)
  11 clustering (k-means and Gaussian mixture / EM)
   2 bias and randomization (reporting bias over time, shuffled split)

Writes data/processed/extra_results.json. The cheap analyses in backend/analytics.py (covariance, ACF,
t / F tests, regression, SVD, outliers) are computed live by the dashboard instead.

Run:   PYTHONPATH=. python -m backend.extra_pipeline          (about 2-4 minutes)

Author: Saamarth Attray (front end) and Zareena Yussouff (back end)
"""
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (accuracy_score, adjusted_rand_score, average_precision_score, calinski_harabasz_score,
                             davies_bouldin_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
                             silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from backend import analytics
from backend.contract import CLEAN_PARQUET, EXTRA_RESULTS_JSON
from backend.pipeline import (PCA_FEATURES, _design_matrix, _json_default, _sanitize, _transform_matrix)

SEED = 42
KNN_TRAIN_ROWS = 30_000          # brute-force KNN is O(train x test); the other models use every training row
KNN_K_GRID = [1, 3, 5, 7, 9, 11, 15, 21, 31, 51, 75, 101]
TREE_DEPTH_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 1.0, 0.05)]
CV_ROWS = 30_000


# ----------------------------------------------------------------------------------------------
# classification + evaluation
# ----------------------------------------------------------------------------------------------
def _eval(y_true, proba) -> dict:
    """Metrics at 0.5, a thinned ROC curve, and exact confusion counts on a threshold grid."""
    pred = (proba >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_true, proba)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 80).astype(int))
    pos, neg = y_true == 1, y_true == 0
    grid = {"t": THRESHOLDS, "tp": [], "fp": [], "tn": [], "fn": []}
    for t in THRESHOLDS:
        p = proba >= t
        grid["tp"].append(int((p & pos).sum())); grid["fp"].append(int((p & neg).sum()))
        grid["tn"].append(int((~p & neg).sum())); grid["fn"].append(int((~p & pos).sum()))
    return {
        "metrics": {"accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred, zero_division=0),
                    "recall": recall_score(y_true, pred), "f1": f1_score(y_true, pred),
                    "roc_auc": roc_auc_score(y_true, proba), "pr_auc": average_precision_score(y_true, proba)},
        "roc": {"fpr": fpr[keep].tolist(), "tpr": tpr[keep].tolist()},
        "thresholds": grid,
    }


def classification_suite(df: pd.DataFrame) -> dict:
    known = df.dropna(subset=["STRIKE_CAUSED_DAMAGE"])
    X, _ = _design_matrix(known)
    y = known["STRIKE_CAUSED_DAMAGE"].astype(int).to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(X.to_numpy(float), y, test_size=0.2, stratify=y, random_state=SEED)
    scaler = StandardScaler().fit(X_tr)
    A, B = scaler.transform(X_tr), scaler.transform(X_te)
    out = {"n_rows": int(len(y)), "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
           "n_features": int(X.shape[1]), "positive_rate": float(y.mean()), "split": "80/20 stratified, shuffled, seed 42",
           "thresholds": THRESHOLDS, "models": {}}

    # ---- KNN: neighbors computed once, every k read off the sorted neighbor list ----------------
    sub_idx = train_test_split(np.arange(len(y_tr)), train_size=KNN_TRAIN_ROWS, stratify=y_tr, random_state=SEED)[0]
    As, ys = A[sub_idx], y_tr[sub_idx]
    a_idx, v_idx = train_test_split(np.arange(len(ys)), test_size=0.2, stratify=ys, random_state=SEED)
    nn = NearestNeighbors(n_neighbors=max(KNN_K_GRID), algorithm="brute", n_jobs=-1).fit(As[a_idx])
    v_nb = nn.kneighbors(As[v_idx], return_distance=False)
    val_auc = {k: roc_auc_score(ys[v_idx], ys[a_idx][v_nb[:, :k]].mean(axis=1)) for k in KNN_K_GRID}
    best_k = max(val_auc, key=val_auc.get)
    nn_full = NearestNeighbors(n_neighbors=max(KNN_K_GRID), algorithm="brute", n_jobs=-1).fit(As)
    te_nb = nn_full.kneighbors(B, return_distance=False)
    knn_variants = []
    for k in KNN_K_GRID:
        proba = ys[te_nb[:, :k]].mean(axis=1)
        knn_variants.append({"param": k, "val_roc_auc": float(val_auc[k]), **_eval(y_te, proba)})
    out["models"]["KNN"] = {"param_name": "k (neighbors)", "best_param": best_k, "variants": knn_variants,
                            "note": f"Fit on a {KNN_TRAIN_ROWS:,}-row stratified training sample (brute-force distances); "
                                    f"k chosen by validation ROC-AUC inside that sample."}

    # ---- decision tree: depth grid, validation inside the training set --------------------------
    t_idx, tv_idx = train_test_split(np.arange(len(y_tr)), test_size=0.2, stratify=y_tr, random_state=SEED)
    tree_variants, tree_val = [], {}
    for d in TREE_DEPTH_GRID:
        mk = lambda: DecisionTreeClassifier(max_depth=d, min_samples_leaf=50, class_weight="balanced", random_state=SEED)
        tree_val[d] = roc_auc_score(y_tr[tv_idx], mk().fit(A[t_idx], y_tr[t_idx]).predict_proba(A[tv_idx])[:, 1])
        proba = mk().fit(A, y_tr).predict_proba(B)[:, 1]
        tree_variants.append({"param": d, "val_roc_auc": float(tree_val[d]), **_eval(y_te, proba)})
    out["models"]["Decision tree"] = {"param_name": "max depth", "best_param": max(tree_val, key=tree_val.get),
                                      "variants": tree_variants,
                                      "note": "min_samples_leaf = 50, class_weight = balanced; depth chosen by validation ROC-AUC."}

    # ---- Naive Bayes and LDA --------------------------------------------------------------------
    for name, model, note in [
            ("Naive Bayes", GaussianNB(), "Gaussian Naive Bayes on the standardized design matrix (one-hot columns treated as Gaussian)."),
            ("LDA", LinearDiscriminantAnalysis(), "Linear discriminant analysis, shared covariance, priors from the training data.")]:
        proba = model.fit(A, y_tr).predict_proba(B)[:, 1]
        out["models"][name] = {"param_name": None, "best_param": None, "variants": [{"param": None, **_eval(y_te, proba)}],
                               "note": note}

    # ---- 5-fold stratified cross-validation on a sample (all four models, same folds) ------------
    cv_idx = train_test_split(np.arange(len(y)), train_size=min(CV_ROWS, len(y)), stratify=y, random_state=SEED)[0]
    Xc = StandardScaler().fit_transform(X.to_numpy(float)[cv_idx]); yc = y[cv_idx]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_models = {
        "KNN": KNeighborsClassifier(n_neighbors=best_k, algorithm="brute", n_jobs=-1),
        "Decision tree": DecisionTreeClassifier(max_depth=out["models"]["Decision tree"]["best_param"],
                                                min_samples_leaf=50, class_weight="balanced", random_state=SEED),
        "Naive Bayes": GaussianNB(), "LDA": LinearDiscriminantAnalysis()}
    cv = {}
    for name, model in cv_models.items():
        r = cross_validate(model, Xc, yc, cv=folds, scoring=["accuracy", "f1", "roc_auc"])
        cv[name] = {"accuracy": r["test_accuracy"].tolist(), "f1": r["test_f1"].tolist(), "roc_auc": r["test_roc_auc"].tolist()}
    out["cv"] = {"folds": 5, "n_rows": int(len(yc)), "scores": cv,
                 "settings": {"KNN k": best_k, "Decision tree depth": out["models"]["Decision tree"]["best_param"]}}
    return out


# ----------------------------------------------------------------------------------------------
# clustering: k-means vs Gaussian mixture (EM)
# ----------------------------------------------------------------------------------------------
def clustering_suite(df: pd.DataFrame) -> dict:
    complete = df.dropna(subset=PCA_FEATURES)
    complete = complete[~(complete["OUTLIER_HEIGHT"] | complete["OUTLIER_SPEED"] | complete["OUTLIER_DISTANCE"])]
    Xs = StandardScaler().fit_transform(_transform_matrix(complete))
    rng = np.random.default_rng(SEED)
    sil_idx = rng.choice(len(Xs), size=min(10_000, len(Xs)), replace=False)
    ks = list(range(2, 9))
    scan = {"k": ks, "kmeans": [], "gmm": []}
    labels = {"kmeans": {}, "gmm": {}}
    gmms = {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=5, random_state=SEED).fit(Xs)
        scan["kmeans"].append({"inertia": float(km.inertia_), "silhouette": float(silhouette_score(Xs[sil_idx], km.labels_[sil_idx])),
                               "davies_bouldin": float(davies_bouldin_score(Xs, km.labels_)),
                               "calinski_harabasz": float(calinski_harabasz_score(Xs, km.labels_))})
        gm = GaussianMixture(n_components=k, covariance_type="full", n_init=2, random_state=SEED).fit(Xs)
        gl = gm.predict(Xs)
        scan["gmm"].append({"bic": float(gm.bic(Xs)), "aic": float(gm.aic(Xs)), "avg_loglik": float(gm.score(Xs)),
                            "silhouette": float(silhouette_score(Xs[sil_idx], gl[sil_idx])),
                            "davies_bouldin": float(davies_bouldin_score(Xs, gl)),
                            "calinski_harabasz": float(calinski_harabasz_score(Xs, gl)),
                            "n_iter": int(gm.n_iter_), "converged": bool(gm.converged_)})
        labels["kmeans"][k], labels["gmm"][k] = km.labels_, gl
        gmms[k] = gm
    best_k_km = ks[int(np.argmax([r["silhouette"] for r in scan["kmeans"]]))]
    best_k_gm = ks[int(np.argmin([r["bic"] for r in scan["gmm"]]))]

    # EM convergence: refit one iteration at a time, warm-started, and record the log-likelihood lower bound
    em_trace = []
    gm = GaussianMixture(n_components=best_k_gm, covariance_type="full", max_iter=1, warm_start=True,
                         init_params="kmeans", random_state=SEED, tol=0.0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(60):
            gm.fit(Xs)
            em_trace.append(float(gm.score(Xs)))
    comp = gmms[best_k_gm]
    pca = PCA(n_components=2, random_state=SEED).fit(Xs)
    pts = rng.choice(len(Xs), size=4000, replace=False)
    coords = pca.transform(Xs[pts])
    ari = {str(k): float(adjusted_rand_score(labels["kmeans"][k], labels["gmm"][k])) for k in ks}
    return {
        "features": PCA_FEATURES, "n_rows": int(len(Xs)), "ks": ks, "scan": scan,
        "best_k_kmeans": best_k_km, "best_k_gmm": best_k_gm,
        "selection": {"kmeans": "highest silhouette", "gmm": "lowest BIC"},
        "em_trace": {"k": best_k_gm, "avg_loglik_by_iteration": em_trace},
        "gmm_components": {"k": best_k_gm, "weights": comp.weights_.tolist(), "means_standardized": comp.means_.tolist(),
                           "converged": bool(comp.converged_), "n_iter": int(comp.n_iter_)},
        "adjusted_rand_kmeans_vs_gmm": ari,
        "sample": {"pc1": coords[:, 0].tolist(), "pc2": coords[:, 1].tolist(),
                   "kmeans": {str(k): labels["kmeans"][k][pts].tolist() for k in ks},
                   "gmm": {str(k): labels["gmm"][k][pts].tolist() for k in ks},
                   "damage": [None if np.isnan(v) else int(v) for v in complete["STRIKE_CAUSED_DAMAGE"].to_numpy()[pts]]},
        "pca_explained_2d": float(pca.explained_variance_ratio_.sum()),
    }


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CLEAN_PARQUET)
    print("1/3 bias + randomization ...")
    bias = {"reporting": analytics.reporting_bias(df), "split_shuffled": analytics.split_summary(df),
            "split_chronological": analytics.split_summary(df, shuffle=False)}
    print("2/3 classification + cross-validation ...")
    clf = classification_suite(df)
    print(f"   done at {time.time() - t0:.0f}s\n3/3 clustering (k-means + GMM/EM) ...")
    clu = clustering_suite(df)
    results = _sanitize({"meta": {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                  "n_rows": int(len(df))}, "bias": bias, "classification_suite": clf, "clustering_suite": clu})
    EXTRA_RESULTS_JSON.write_text(json.dumps(results, default=_json_default))
    print(f"wrote {EXTRA_RESULTS_JSON.name} ({EXTRA_RESULTS_JSON.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
