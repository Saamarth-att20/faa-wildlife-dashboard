"""
Tab - PCA / SVD and outliers. Objective 12: singular values, explained variance, condition number (SVD of the
centered, optionally standardized data matrix) and outlier detection / removal with IQR or z-score.

Author: Saamarth Attray (front end) and Zareena Yussouff (back end)
"""
from functools import lru_cache

import dash_bootstrap_components as dbc
import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, dcc, html
from plotly.subplots import make_subplots

from backend import analytics
from dashboard import theme
from dashboard.components import card, control, controls, fmt2, grid, kpi, observation, radio, select, switch, table
from dashboard.data import years_df

FEATURE_LABELS = {"HEIGHT": "Height", "SPEED": "Speed", "DISTANCE": "Distance", "NUM_ENGS": "Engines",
                  "AC_MASS": "Aircraft mass", "NUM_STRUCK": "Animals struck", "INCIDENT_MONTH": "Month",
                  "INCIDENT_YEAR": "Year"}
OUT_FEATURES = {"HEIGHT": "Height (ft)", "SPEED": "Speed (knots)", "DISTANCE": "Distance (nm)",
                "NUM_STRUCK": "Animals struck", "TOTAL_COST": "Total cost ($)"}


def layout():
    return html.Div([
        html.H4("PCA / SVD", className="section-h"),
        controls([
            control("Features", dbc.Checklist(id="dc-feats", className="radio", inline=True,
                                              options=[{"label": v, "value": k} for k, v in FEATURE_LABELS.items()],
                                              value=["HEIGHT", "SPEED", "DISTANCE", "NUM_ENGS", "AC_MASS", "NUM_STRUCK"])),
            control("Scale", switch("dc-scale", "Standardize columns", True), width="240px",
                    help="Without standardizing, the column with the biggest units dominates the SVD."),
        ]),
        html.Div(id="dc-tiles", className="kpi-row"),
        grid([
            card("Singular values", [dcc.Graph(id="dc-sv", config={"displaylogo": False})],
                 subtitle="From the SVD of the centered data matrix."),
            card("Explained variance", [dcc.Graph(id="dc-ev", config={"displaylogo": False})],
                 subtitle="Share of variance per component = squared singular value / sum of squares."),
            card("Right singular vectors (loadings)", [dcc.Graph(id="dc-vt", config={"displaylogo": False})]),
            card("Reading the SVD", [html.Div(id="dc-obs")]),
        ]),
        html.H4("Outlier detection and removal", className="section-h"),
        controls([
            control("Measure", select("do-feature", [{"label": v, "value": k} for k, v in OUT_FEATURES.items()], "SPEED"),
                    width="240px"),
            control("Method", radio("do-method", [{"label": "IQR fence", "value": "iqr"},
                                                  {"label": "z-score", "value": "z"}], "iqr"), width="240px"),
            control("IQR multiplier k", dcc.Slider(id="do-k", min=1, max=3, step=0.25, value=1.5,
                                                   marks={1: "1.00", 1.5: "1.50", 2: "2.00", 3: "3.00"}),
                    help="Fence = Q1 - k * IQR and Q3 + k * IQR."),
            control("z threshold", dcc.Slider(id="do-z", min=2, max=5, step=0.5, value=3,
                                              marks={2: "2.00", 3: "3.00", 4: "4.00", 5: "5.00"}),
                    help="Flag values more than z standard deviations from the mean."),
            control("Scale", switch("do-log", "log(1 + x)", False), width="200px"),
        ]),
        html.Div(id="do-tiles", className="kpi-row"),
        grid([
            card("Before and after removal", [dcc.Graph(id="do-box", config={"displaylogo": False})]),
            card("Summary statistics", [html.Div(id="do-table"), html.Div(id="do-obs")]),
        ]),
    ])


@lru_cache(maxsize=32)
def _svd(years, feats, scale):
    return analytics.svd_summary(years_df(list(years)), list(feats), scale)


def register(app):
    @app.callback(Output("dc-tiles", "children"), Output("dc-sv", "figure"), Output("dc-ev", "figure"),
                  Output("dc-vt", "figure"), Output("dc-obs", "children"),
                  Input("dc-feats", "value"), Input("dc-scale", "value"), Input("g-years", "value"))
    def _svd_update(feats, scale, years):
        feats = [f for f in FEATURE_LABELS if f in (feats or [])]
        if len(feats) < 2:
            e = theme.empty_figure("Select at least two features", 320)
            return [], e, e, e, observation("Pick two or more features.")
        r = _svd(tuple(years), tuple(feats), bool(scale))
        other = _svd(tuple(years), tuple(feats), not bool(scale))
        scaled, unscaled = (r, other) if scale else (other, r)
        s = np.array(r["singular_values"])
        pcs = [f"PC{i + 1}" for i in range(len(s))]
        tiles = [
            kpi("Condition number", fmt2(r["condition_number"]), "largest / smallest singular value", accent=True),
            kpi("Condition, standardized", fmt2(scaled["condition_number"]), "columns on the same scale"),
            kpi("Condition, not standardized", fmt2(unscaled["condition_number"]), "raw units"),
            kpi("Rank", f"{r['rank']}", f"of {len(feats)} columns; {r['n_rows']:,} strikes"),
        ]
        fig_s = go.Figure(go.Bar(x=pcs, y=s, marker_color=theme.BLUE, text=[fmt2(v) for v in s], textposition="outside",
                                 cliponaxis=False, hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
        theme.style(fig_s, height=330, title="Singular values", x_title="Component", y_title="Singular value")
        fig_s.update_xaxes(showgrid=False)
        ev, cum = np.array(r["explained_variance_ratio"]), np.array(r["cumulative_variance"])
        fig_e = go.Figure()
        fig_e.add_trace(go.Bar(x=pcs, y=ev * 100, name="Each component", marker_color=theme.BLUE,
                               hovertemplate="%{x}: %{y:.2f}%<extra></extra>"))
        fig_e.add_trace(go.Scatter(x=pcs, y=cum * 100, mode="lines+markers", name="Cumulative", line=dict(color=theme.ORANGE, width=2),
                                   marker=dict(size=8), hovertemplate="%{x}: %{y:.2f}% cumulative<extra></extra>"))
        fig_e.add_hline(y=90, line=dict(color=theme.MUTED, dash="dash", width=1), annotation_text="90%", annotation_position="top left")
        theme.style(fig_e, height=330, legend=True, title="Explained variance", x_title="Component", y_title="Variance explained (%)")
        fig_e.update_yaxes(range=[0, 105])
        fig_e.update_xaxes(showgrid=False)
        vt = np.array(r["right_singular_vectors"])[:min(4, len(s))]
        labels = [FEATURE_LABELS[f] for f in feats]
        fig_v = go.Figure(go.Heatmap(
            z=vt.T, x=pcs[:len(vt)], y=labels, zmin=-1, zmax=1, colorscale=theme.DIVERGING, xgap=2, ygap=2,
            text=[[f"{v:+.2f}" for v in row] for row in vt.T], texttemplate="%{text}", textfont=dict(size=12, color=theme.INK),
            hovertemplate="%{y} on %{x}: %{z:+.2f}<extra></extra>",
            colorbar=dict(title=dict(text="Loading", side="right"), thickness=12, outlinewidth=0, tickformat=".2f")))
        theme.style(fig_v, height=330, title="Loadings of the first components", x_title="Component", y_title="Feature")
        fig_v.update_yaxes(autorange="reversed", showgrid=False)
        fig_v.update_xaxes(showgrid=False, side="top")
        k90 = int(np.searchsorted(cum, 0.9) + 1)
        text = (f"The first component explains {fmt2(ev[0] * 100, suffix='%')} of the variance and {k90} of {len(s)} components reach 90%. "
                f"The condition number is {fmt2(scaled['condition_number'])} after standardizing but {fmt2(unscaled['condition_number'])} on raw "
                "units: without scaling, columns with large units dominate and the matrix looks badly conditioned. "
                "A condition number far above 30 would warn of near-linear dependence between columns.")
        return tiles, fig_s, fig_e, fig_v, observation(text)

    @app.callback(Output("do-tiles", "children"), Output("do-box", "figure"), Output("do-table", "children"),
                  Output("do-obs", "children"),
                  Input("do-feature", "value"), Input("do-method", "value"), Input("do-k", "value"), Input("do-z", "value"),
                  Input("do-log", "value"), Input("g-years", "value"))
    def _outliers(feature, method, k, z, log, years):
        d = years_df(years)
        s = d[feature].dropna().astype(float)
        r = analytics.outlier_summary(s, method, float(k), float(z), bool(log))
        if r["after"] is None:
            return [], theme.empty_figure("Everything flagged", 320), "", observation("All values were flagged.")
        label = OUT_FEATURES[feature] + (" (log1p)" if log else "")
        tiles = [kpi("Values checked", f"{r['before']['n']:,}", label),
                 kpi("Flagged as outliers", f"{r['n_outliers']:,}", fmt2(r["share_outliers"] * 100, suffix="% of values"), accent=True),
                 kpi("Lower fence", fmt2(r["lower"]), "values below are flagged"), kpi("Upper fence", fmt2(r["upper"]), "values above are flagged")]
        v = np.log1p(s) if log else s
        keep = v[(v >= r["lower"]) & (v <= r["upper"])]
        samp = lambda x: x.sample(min(len(x), 8000), random_state=3)
        fig = go.Figure()
        fig.add_trace(go.Box(y=samp(v), name="Before removal", marker_color=theme.BLUE, boxmean=True, line=dict(width=1.5)))
        fig.add_trace(go.Box(y=samp(keep), name="After removal", marker_color=theme.ORANGE, boxmean=True, line=dict(width=1.5)))
        theme.style(fig, height=380, legend=True, title=f"{label}: before vs. after removing outliers", x_title="Dataset", y_title=label)
        b, a = r["before"], r["after"]
        rows = [[name, fmt2(b[key]), fmt2(a[key])] for name, key in
                (("Count", "n"), ("Mean", "mean"), ("Median", "median"), ("Std. deviation", "std"), ("Minimum", "min"),
                 ("Maximum", "max"), ("Skewness", "skew"))]
        rows[0] = ["Count", f"{b['n']:,}", f"{a['n']:,}"]
        method_txt = f"IQR fence with k = {fmt2(r['k'])}" if method == "iqr" else f"z-score beyond {fmt2(r['z'])}"
        text = (f"{method_txt} flags {r['n_outliers']:,} of {b['n']:,} values ({fmt2(r['share_outliers'] * 100, suffix='%')}). Removing them moves the mean "
                f"from {fmt2(b['mean'])} to {fmt2(a['mean'])} but barely changes the median ({fmt2(b['median'])} to {fmt2(a['median'])}), "
                f"and the skewness falls from {fmt2(b['skew'])} to {fmt2(a['skew'])}. Right-skewed measures flag many 'outliers' on the raw scale; "
                "switching to the log scale shows how many are just the long tail. Cost outliers are real high-severity events, so we flag them rather than delete them.")
        return tiles, fig, table(["Statistic", "Before", "After"], rows), observation(text)
