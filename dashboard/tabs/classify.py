"""
Tab - Classification and evaluation. Objectives 10 and 9: KNN, decision tree, Naive Bayes and LDA compared
on one shuffled 80/20 split; 5-fold cross-validation, ROC / AUC, and confusion matrices at any threshold.
Results come from data/processed/extra_results.json (backend/extra_pipeline.py).

Author: Saamarth Attray (front end) and Zareena Yussouff (back end)
"""
import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

from dashboard import theme
from dashboard.components import (card, control, controls, fmt2, grid, kpi, observation, radio, table, waiting)
from dashboard.data import get_extra

MODELS = ["KNN", "Decision tree", "Naive Bayes", "LDA"]
MODEL_COLOR = {"KNN": theme.BLUE, "Decision tree": theme.ORANGE, "Naive Bayes": theme.AQUA, "LDA": theme.VIOLET}
CV_METRICS = {"roc_auc": "ROC-AUC", "f1": "F1", "accuracy": "Accuracy"}


def layout():
    ex = get_extra()
    if ex is None:
        return waiting("extra_results.json was not found. Run `python -m backend.extra_pipeline`.")
    c = ex["classification_suite"]
    return html.Div([
        html.P(f"Goal: predict whether a strike causes damage. {c['n_rows']:,} strikes with a known outcome "
               f"({fmt2(c['positive_rate'] * 100, suffix='%')} caused damage), {c['split']}: {c['n_train']:,} train, "
               f"{c['n_test']:,} test, {c['n_features']} features.", className="lede"),
        controls([
            control("Model", radio("cl-model", [{"label": m, "value": m} for m in MODELS], "LDA")),
            control("Hyperparameter", dcc.Slider(id="cl-param", min=0, max=0, step=1, value=0, marks={0: "-"}, disabled=True),
                    help="KNN: number of neighbors k. Decision tree: maximum depth. Naive Bayes and LDA have none here."),
            control("Decision threshold", dcc.Slider(id="cl-thr", min=0.05, max=0.95, step=0.05, value=0.5,
                                                     marks={0.05: "0.05", 0.25: "0.25", 0.5: "0.50", 0.75: "0.75", 0.95: "0.95"}),
                    help="Predict 'damage' when the model's probability is at least this value."),
        ]),
        html.Div(id="cl-tiles", className="kpi-row"),
        grid([
            card("Confusion matrix", [dcc.Graph(id="cl-cm", config={"displaylogo": False})],
                 subtitle="Selected model at the selected threshold, on the held-out test set. Color = share of each actual class."),
            card("ROC curves", [dcc.Graph(id="cl-roc", config={"displaylogo": False})],
                 subtitle="All four models. The selected model uses your hyperparameter; the others use their best setting."),
            card("Model comparison", [html.Div(id="cl-table")], span=2,
                 subtitle="Every model at the selected threshold (AUC does not depend on the threshold)."),
            card("5-fold cross-validation", [
                controls([control("Metric", radio("cl-cvmetric", [{"label": v, "value": k} for k, v in CV_METRICS.items()], "roc_auc"))]),
                dcc.Graph(id="cl-cv", config={"displaylogo": False})],
                 subtitle="Each dot is one fold; the box shows the spread. Stratified folds, 30,000-strike sample."),
            card("Choosing the hyperparameter", [dcc.Graph(id="cl-hyper", config={"displaylogo": False})],
                 subtitle="Validation ROC-AUC (inside the training set) and test ROC-AUC for each setting."),
            card("Reading the results", [html.Div(id="cl-obs")], span=2),
        ]),
    ])


def _variant(model_entry, param_idx=None):
    variants = model_entry["variants"]
    if param_idx is None:  # best setting
        best = model_entry["best_param"]
        for v in variants:
            if v["param"] == best:
                return v
        return variants[0]
    return variants[min(int(param_idx), len(variants) - 1)]


def _at_threshold(variant, thr):
    g = variant["thresholds"]
    i = int(np.argmin(np.abs(np.array(g["t"]) - thr)))
    tp, fp, tn, fn = g["tp"][i], g["fp"][i], g["tn"][i], g["fn"][i]
    n = tp + fp + tn + fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "accuracy": (tp + tn) / n, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def register(app):
    @app.callback(Output("cl-param", "min"), Output("cl-param", "max"), Output("cl-param", "marks"),
                  Output("cl-param", "value"), Output("cl-param", "disabled"), Input("cl-model", "value"))
    def _param(model):
        ex = get_extra()
        if ex is None:
            return 0, 0, {0: "-"}, 0, True
        m = ex["classification_suite"]["models"][model]
        if m["param_name"] is None:
            return 0, 0, {0: "none"}, 0, True
        params = [v["param"] for v in m["variants"]]
        marks = {i: str(p) for i, p in enumerate(params)}
        return 0, len(params) - 1, marks, params.index(m["best_param"]), False

    @app.callback(Output("cl-tiles", "children"), Output("cl-cm", "figure"), Output("cl-roc", "figure"),
                  Output("cl-table", "children"), Output("cl-obs", "children"),
                  Input("cl-model", "value"), Input("cl-param", "value"), Input("cl-thr", "value"))
    def _main(model, param_idx, thr):
        ex = get_extra()
        if ex is None:
            e = theme.empty_figure("extra_results.json not found", 320)
            return [], e, e, "", ""
        models = ex["classification_suite"]["models"]
        chosen = {m: _variant(models[m], None) for m in MODELS}
        entry = models[model]
        if entry["param_name"] is not None:
            chosen[model] = _variant(entry, param_idx)
        var = chosen[model]
        at = _at_threshold(var, float(thr))
        setting = (f"{entry['param_name']} = {var['param']}" if entry["param_name"] else "no tuning parameter")
        tiles = [
            kpi("Accuracy", theme.pct(at["accuracy"]), setting),
            kpi("Precision", theme.pct(at["precision"]), "of predicted damage, share that was real"),
            kpi("Recall", theme.pct(at["recall"]), "of real damage, share caught", accent=True),
            kpi("F1", fmt2(at["f1"]), "balance of precision and recall"),
            kpi("ROC-AUC", fmt2(var["metrics"]["roc_auc"]), "0.50 = coin flip, 1.00 = perfect"),
        ]
        cm = np.array([[at["tn"], at["fp"]], [at["fn"], at["tp"]]], dtype=float)
        row = cm / cm.sum(axis=1, keepdims=True)
        text = [[f"{int(cm[i, j]):,}<br>{row[i, j] * 100:.2f}%" for j in range(2)] for i in range(2)]
        fig_cm = go.Figure(go.Heatmap(z=row, x=["Predicted: No damage", "Predicted: Damage"], y=["Actual: No damage", "Actual: Damage"],
                                      zmin=0, zmax=1, colorscale=theme.BLUE_SCALE, showscale=False, xgap=3, ygap=3,
                                      hovertemplate="%{y}, %{x}<extra></extra>"))
        for i in range(2):
            for j in range(2):
                fig_cm.add_annotation(x=j, y=i, text=text[i][j], showarrow=False,
                                      font=dict(size=14, color="white" if row[i, j] > 0.5 else theme.INK))
        theme.style(fig_cm, height=360, title=f"{model} at threshold {fmt2(thr)}", x_title="Predicted class", y_title="Actual class")
        fig_cm.update_yaxes(autorange="reversed", showgrid=False)
        fig_cm.update_xaxes(showgrid=False)

        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(color=theme.MUTED, dash="dash", width=1.5)))
        for m in MODELS:
            v = chosen[m]
            fig_roc.add_trace(go.Scatter(
                x=v["roc"]["fpr"], y=v["roc"]["tpr"], mode="lines", name=f"{m} (AUC {fmt2(v['metrics']['roc_auc'])})",
                line=dict(color=MODEL_COLOR[m], width=3 if m == model else 1.6), hovertemplate=m + ": FPR %{x:.2f}, TPR %{y:.2f}<extra></extra>"))
        theme.style(fig_roc, height=360, legend=True, title="ROC curves on the test set", x_title="False positive rate", y_title="True positive rate")
        fig_roc.update_layout(legend=dict(orientation="v", x=0.98, xanchor="right", y=0.02, yanchor="bottom"))
        fig_roc.update_xaxes(range=[0, 1]); fig_roc.update_yaxes(range=[0, 1.02])

        rows = []
        for m in MODELS:
            v = chosen[m]; a = _at_threshold(v, float(thr))
            rows.append([m + (" (selected)" if m == model else ""), (f"{v['param']}" if models[m]["param_name"] else "-"),
                         fmt2(a["accuracy"]), fmt2(a["precision"]), fmt2(a["recall"]), fmt2(a["f1"]),
                         fmt2(v["metrics"]["roc_auc"]), fmt2(v["metrics"]["pr_auc"])])
        tbl = table(["Model", "Setting", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"], rows,
                    align=["l", "r", "r", "r", "r", "r", "r", "r"])
        by_auc = sorted(MODELS, key=lambda m: -chosen[m]["metrics"]["roc_auc"])
        base = 1 - ex["classification_suite"]["positive_rate"]
        obs = (f"{by_auc[0]} has the highest ROC-AUC ({fmt2(chosen[by_auc[0]]['metrics']['roc_auc'])}) and {by_auc[-1]} the lowest "
               f"({fmt2(chosen[by_auc[-1]]['metrics']['roc_auc'])}). Only {fmt2((1 - base) * 100, suffix='%')} of strikes cause damage, so always "
               f"answering 'no damage' is {fmt2(base * 100, suffix='%')} accurate: accuracy alone is misleading. At threshold {fmt2(thr)} the "
               f"selected {model} catches {fmt2(at['recall'] * 100, suffix='%')} of real damage with {fmt2(at['precision'] * 100, suffix='%')} precision. "
               "Lowering the threshold raises recall and lowers precision. Naive Bayes assumes independent Gaussian features, which one-hot columns "
               "break, so it over-predicts damage.")
        return tiles, fig_cm, fig_roc, tbl, observation(obs)

    @app.callback(Output("cl-cv", "figure"), Output("cl-hyper", "figure"),
                  Input("cl-cvmetric", "value"), Input("cl-model", "value"), Input("cl-param", "value"))
    def _cv(metric, model, param_idx):
        ex = get_extra()
        if ex is None:
            e = theme.empty_figure("extra_results.json not found", 320)
            return e, e
        c = ex["classification_suite"]
        fig = go.Figure()
        for m in MODELS:
            vals = c["cv"]["scores"][m][metric]
            fig.add_trace(go.Box(y=vals, name=m, boxpoints="all", jitter=0.4, pointpos=0, marker=dict(color=MODEL_COLOR[m], size=8),
                                 line=dict(color=MODEL_COLOR[m], width=1.5), boxmean=True,
                                 hovertemplate=m + ": %{y:.2f}<extra></extra>"))
        theme.style(fig, height=340, legend=False, title=f"5-fold cross-validation: {CV_METRICS[metric]}", x_title="Model",
                    y_title=CV_METRICS[metric])
        fig.update_yaxes(tickformat=".2f")

        entry = c["models"][model]
        if entry["param_name"] is None:
            fig_h = theme.empty_figure(f"{model} has no hyperparameter to tune here", 340)
        else:
            xs = [v["param"] for v in entry["variants"]]
            fig_h = go.Figure()
            fig_h.add_trace(go.Scatter(x=xs, y=[v["val_roc_auc"] for v in entry["variants"]], mode="lines+markers",
                                       name="Validation ROC-AUC", line=dict(color=theme.BLUE, width=2)))
            fig_h.add_trace(go.Scatter(x=xs, y=[v["metrics"]["roc_auc"] for v in entry["variants"]], mode="lines+markers",
                                       name="Test ROC-AUC", line=dict(color=theme.ORANGE, width=2)))
            sel = entry["variants"][min(int(param_idx or 0), len(xs) - 1)]
            fig_h.add_vline(x=sel["param"], line=dict(color=theme.INK, width=1.5, dash="dash"))
            theme.style(fig_h, height=340, legend=True, title=f"{model}: ROC-AUC vs. {entry['param_name']}",
                        x_title=entry["param_name"].capitalize(), y_title="ROC-AUC")
            fig_h.update_yaxes(tickformat=".2f")
            if model == "KNN":
                fig_h.update_xaxes(type="log")
        return fig, fig_h
