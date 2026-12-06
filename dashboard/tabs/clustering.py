"""
Tab - Clustering. Objective 11: k-means vs. Gaussian mixture model fitted with the EM algorithm; choosing k with
silhouette / inertia (k-means) and BIC / AIC (GMM); EM log-likelihood by iteration.
Results come from data/processed/extra_results.json (backend/extra_pipeline.py).

Author: Saamarth Attray (front end) and Zareena Yussouff (back end)
"""
import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, dcc, html
from plotly.subplots import make_subplots

from dashboard import theme
from dashboard.components import card, control, controls, fmt2, grid, kpi, observation, radio, table, waiting
from dashboard.data import get_extra

ALGS = {"kmeans": "k-means", "gmm": "Gaussian mixture (EM)"}


def layout():
    ex = get_extra()
    if ex is None:
        return waiting("extra_results.json was not found. Run `python -m backend.extra_pipeline`.")
    c = ex["clustering_suite"]
    return html.Div([
        html.P(f"{c['n_rows']:,} strikes with HEIGHT, SPEED, DISTANCE, ENGINES, MASS and ANIMALS reported, log-transformed where skewed "
               "and standardized. The scatter shows 4,000 random strikes on the first two principal components.", className="lede"),
        controls([
            control("Algorithm", radio("cu-alg", [{"label": v, "value": k} for k, v in ALGS.items()], "kmeans")),
            control("Number of clusters k", dcc.Slider(id="cu-k", min=2, max=8, step=1, value=c["best_k_kmeans"],
                                                       marks={k: str(k) for k in range(2, 9)}),
                    help="Best k by silhouette (k-means) or BIC (GMM) is marked in the quality plot."),
        ]),
        html.Div(id="cu-tiles", className="kpi-row"),
        grid([
            card("Clusters on the first two principal components", [dcc.Graph(id="cu-scatter", config={"displaylogo": False})]),
            card("Choosing k", [dcc.Graph(id="cu-scan", config={"displaylogo": False})],
                 subtitle="The orange dot is the selected k."),
            card("EM algorithm: log-likelihood per iteration", [dcc.Graph(id="cu-em", config={"displaylogo": False})],
                 subtitle="The mixture's average log-likelihood after each EM iteration; it never decreases and flattens at convergence."),
            card("Quality metrics at the selected k", [html.Div(id="cu-table")]),
            card("Reading the results", [html.Div(id="cu-obs")], span=2),
        ]),
    ])


def register(app):
    @app.callback(Output("cu-k", "value"), Input("cu-alg", "value"))
    def _default_k(alg):
        c = get_extra()["clustering_suite"]
        return c["best_k_kmeans"] if alg == "kmeans" else c["best_k_gmm"]

    @app.callback(Output("cu-tiles", "children"), Output("cu-scatter", "figure"), Output("cu-scan", "figure"),
                  Output("cu-em", "figure"), Output("cu-table", "children"), Output("cu-obs", "children"),
                  Input("cu-alg", "value"), Input("cu-k", "value"))
    def _update(alg, k):
        ex = get_extra()
        if ex is None:
            e = theme.empty_figure("extra_results.json not found", 320)
            return [], e, e, e, "", ""
        c = ex["clustering_suite"]
        k = int(k)
        i = k - 2
        s = c["sample"]
        labels = np.array(s[alg][str(k)])
        fig = go.Figure()
        for j in range(k):
            m = labels == j
            fig.add_trace(go.Scatter(x=np.array(s["pc1"])[m], y=np.array(s["pc2"])[m], mode="markers", name=f"Cluster {j + 1}",
                                     marker=dict(size=5, color=theme.SERIES[j % 8], opacity=0.55),
                                     hovertemplate=f"Cluster {j + 1}<br>PC1 %{{x:.2f}}, PC2 %{{y:.2f}}<extra></extra>"))
        theme.style(fig, height=380, legend=True, title=f"{ALGS[alg]}, k = {k}",
                    x_title="PC1", y_title="PC2")
        fig.update_layout(legend=dict(orientation="v", x=1.0, y=1.0, xanchor="left", yanchor="top"))

        ks = c["ks"]
        scan = go.Figure()
        if alg == "kmeans":
            scan = make_subplots(specs=[[{"secondary_y": True}]])
            scan.add_trace(go.Scatter(x=ks, y=[r["silhouette"] for r in c["scan"]["kmeans"]], mode="lines+markers", name="Silhouette",
                                      line=dict(color=theme.BLUE, width=2)), secondary_y=False)
            scan.add_trace(go.Scatter(x=ks, y=[r["inertia"] for r in c["scan"]["kmeans"]], mode="lines+markers", name="Inertia",
                                      line=dict(color=theme.MAGENTA, width=2)), secondary_y=True)
            scan.add_trace(go.Scatter(x=[k], y=[c["scan"]["kmeans"][i]["silhouette"]], mode="markers", name="Selected k",
                                      marker=dict(size=14, color=theme.ORANGE, line=dict(color=theme.SURFACE, width=2))), secondary_y=False)
            scan.update_yaxes(title_text="Silhouette (higher is better)", secondary_y=False, tickformat=".2f")
            scan.update_yaxes(title_text="Inertia (look for the elbow)", secondary_y=True, tickformat="~s", showgrid=False)
        else:
            scan = make_subplots(specs=[[{"secondary_y": True}]])
            scan.add_trace(go.Scatter(x=ks, y=[r["bic"] for r in c["scan"]["gmm"]], mode="lines+markers", name="BIC",
                                      line=dict(color=theme.BLUE, width=2)), secondary_y=False)
            scan.add_trace(go.Scatter(x=ks, y=[r["aic"] for r in c["scan"]["gmm"]], mode="lines+markers", name="AIC",
                                      line=dict(color=theme.MAGENTA, width=2, dash="dot")), secondary_y=False)
            scan.add_trace(go.Scatter(x=ks, y=[r["silhouette"] for r in c["scan"]["gmm"]], mode="lines+markers", name="Silhouette",
                                      line=dict(color=theme.AQUA, width=2)), secondary_y=True)
            scan.add_trace(go.Scatter(x=[k], y=[c["scan"]["gmm"][i]["bic"]], mode="markers", name="Selected k",
                                      marker=dict(size=14, color=theme.ORANGE, line=dict(color=theme.SURFACE, width=2))), secondary_y=False)
            scan.update_yaxes(title_text="BIC / AIC (lower is better)", secondary_y=False, tickformat="~s")
            scan.update_yaxes(title_text="Silhouette", secondary_y=True, tickformat=".2f", showgrid=False)
        theme.style(scan, height=380, legend=True, title=f"Quality of {ALGS[alg]} for k = 2 to 8", x_title="Number of clusters k")
        scan.update_xaxes(dtick=1)

        em = c["em_trace"]["avg_loglik_by_iteration"]
        fig_em = go.Figure(go.Scatter(x=list(range(1, len(em) + 1)), y=em, mode="lines+markers", line=dict(color=theme.BLUE, width=2),
                                      marker=dict(size=5), name="Average log-likelihood",
                                      hovertemplate="iteration %{x}: %{y:.2f}<extra></extra>"))
        theme.style(fig_em, height=330, legend=True, title=f"EM convergence for the GMM with k = {c['em_trace']['k']}",
                    x_title="EM iteration", y_title="Average log-likelihood per strike")
        fig_em.update_yaxes(tickformat=".2f")

        km, gm = c["scan"]["kmeans"][i], c["scan"]["gmm"][i]
        rows = [["Silhouette", fmt2(km["silhouette"]), fmt2(gm["silhouette"])],
                ["Davies-Bouldin (lower is better)", fmt2(km["davies_bouldin"]), fmt2(gm["davies_bouldin"])],
                ["Calinski-Harabasz (higher is better)", fmt2(km["calinski_harabasz"]), fmt2(gm["calinski_harabasz"])],
                ["Inertia", fmt2(km["inertia"]), "-"], ["BIC", "-", fmt2(gm["bic"])], ["AIC", "-", fmt2(gm["aic"])],
                ["Average log-likelihood", "-", fmt2(gm["avg_loglik"])], ["EM iterations to converge", "-", f"{gm['n_iter']}"]]
        tbl = table(["Metric", "k-means", "GMM"], rows)
        sizes = np.bincount(labels, minlength=k) / len(labels)
        cur = km if alg == "kmeans" else gm
        tiles = [kpi("Algorithm", ALGS[alg], f"k = {k}"), kpi("Silhouette", fmt2(cur["silhouette"]), "1.00 = well separated", accent=True),
                 kpi("Davies-Bouldin", fmt2(cur["davies_bouldin"]), "lower is better"),
                 kpi("Largest cluster", theme.pct(float(sizes.max())), "share of the sample"),
                 kpi("k-means vs GMM agreement", fmt2(c["adjusted_rand_kmeans_vs_gmm"][str(k)]), "adjusted Rand index, 1.00 = identical")]
        text = (f"k-means peaks at k = {c['best_k_kmeans']} on silhouette ({fmt2(c['scan']['kmeans'][c['best_k_kmeans'] - 2]['silhouette'])}), "
                f"while BIC keeps falling up to k = {c['best_k_gmm']} for the mixture model, so the GMM prefers more, overlapping clusters. "
                f"Silhouette values below about 0.50 mean the groups are not cleanly separated, which is expected for continuous flight "
                f"measurements. At k = {k} the two algorithms agree with an adjusted Rand index of {fmt2(c['adjusted_rand_kmeans_vs_gmm'][str(k)])}. "
                f"The GMM's EM log-likelihood rises quickly and flattens after about {int(np.argmax(np.array(em) >= em[-1] - 0.05)) + 1} iterations, "
                "which is convergence. Unlike k-means, EM gives each strike a probability of belonging to every cluster, and its clusters can be elliptical.")
        return tiles, fig, scan, fig_em, tbl, observation(text)
