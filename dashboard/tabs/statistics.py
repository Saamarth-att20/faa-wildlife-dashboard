"""
Tab - Statistics and similarity. Objective 5: covariance, Pearson / Spearman correlation, distance metrics.
Computed live from the cleaned data for the selected years.

Author: Saamarth Attray (front end) and Zareena Yussouff (back end)
"""
from functools import lru_cache

import dash_bootstrap_components as dbc
import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

from backend import analytics
from dashboard import theme
from dashboard.components import card, control, controls, fmt2, grid, observation, radio, select, switch, table
from dashboard.data import years_df

FEATURE_LABELS = {"HEIGHT": "Height", "SPEED": "Speed", "DISTANCE": "Distance", "NUM_ENGS": "Engines",
                  "AC_MASS": "Aircraft mass", "NUM_STRUCK": "Animals struck", "INCIDENT_MONTH": "Month",
                  "INCIDENT_YEAR": "Year"}
GROUPS = {"SPECIES_GROUP": "Species group", "PHASE_OF_FLIGHT": "Phase of flight", "TIME_OF_DAY": "Time of day",
          "SEASON": "Season", "TYPE_ENG": "Engine type"}


def layout():
    return html.Div([
        controls([
            control("Matrix", radio("st-kind", [{"label": "Pearson correlation", "value": "pearson"},
                                                {"label": "Spearman correlation", "value": "spearman"},
                                                {"label": "Covariance (raw units)", "value": "covariance"}], "pearson"),
                    help="Correlation is covariance divided by both standard deviations, so it is always between -1 and 1."),
            control("Log scale", switch("st-log", "log(1 + x) on skewed columns", False), width="260px",
                    help="HEIGHT, DISTANCE and NUM_STRUCK are heavily right-skewed."),
        ]),
        controls([control("Features", dbc.Checklist(id="st-feats", className="radio", inline=True,
                                                    options=[{"label": v, "value": k} for k, v in FEATURE_LABELS.items()],
                                                    value=list(FEATURE_LABELS)))]),
        grid([
            card("Correlation / covariance heatmap", [dcc.Graph(id="st-heat", config={"displaylogo": False}),
                                                      html.Div(id="st-heat-obs")],
                 subtitle="Pairwise-complete rows (a pair uses every strike where both values are reported). "
                          "Color always shows the implied correlation; the printed number is the selected matrix.",
                 span=2),
            card("Strongest pairs", [html.Div(id="st-pairs")], subtitle="Largest absolute correlations (each pair once)."),
            card("Rows used per pair", [dcc.Graph(id="st-npairs", config={"displaylogo": False})],
                 subtitle="Speed and height are missing for many strikes, so those pairs use far fewer rows."),
        ]),
        html.H4("Distance metrics", className="section-h"),
        controls([
            control("Compare groups of", select("st-group", [{"label": v, "value": k} for k, v in GROUPS.items()],
                                                "SPECIES_GROUP"), width="260px"),
            control("Metric", radio("st-metric", [{"label": m, "value": m} for m in
                                                  ("Euclidean", "Manhattan", "Chebyshev", "Cosine", "Mahalanobis")],
                                    "Euclidean"),
                    help="Distance between group averages of standardized HEIGHT, SPEED, DISTANCE, ENGINES, MASS, ANIMALS."),
        ]),
        grid([card("Distance between group profiles", [dcc.Graph(id="st-dist", config={"displaylogo": False}),
                                                         html.Div(id="st-dist-obs")], span=2)]),
    ])


@lru_cache(maxsize=32)
def _matrix(years, feats, kind, log):
    return analytics.cov_corr(years_df(list(years)), list(feats), kind, log)


@lru_cache(maxsize=32)
def _dist(years, group):
    return analytics.centroid_distances(years_df(list(years)), group)


def _cell(v, kind):
    return fmt2(v) if kind != "covariance" else fmt2(v)


def register(app):
    @app.callback(Output("st-heat", "figure"), Output("st-heat-obs", "children"), Output("st-pairs", "children"),
                  Output("st-npairs", "figure"),
                  Input("st-kind", "value"), Input("st-feats", "value"), Input("st-log", "value"),
                  Input("g-years", "value"))
    def _heat(kind, feats, log, years):
        feats = [f for f in FEATURE_LABELS if f in (feats or [])]
        if len(feats) < 2:
            return theme.empty_figure("Select at least two features", 420), observation("Pick two or more features."), "", \
                   theme.empty_figure("Select at least two features", 300)
        res = _matrix(tuple(years), tuple(feats), kind, bool(log))
        corr = _matrix(tuple(years), tuple(feats), "spearman" if kind == "spearman" else "pearson", bool(log))
        m, z = np.array(res["matrix"]), np.array(corr["matrix"])
        labels = [FEATURE_LABELS[f] for f in feats]
        fig = go.Figure(go.Heatmap(
            z=z, x=labels, y=labels, zmin=-1, zmax=1, colorscale=theme.DIVERGING, xgap=2, ygap=2,
            text=[[fmt2(v) for v in row] for row in m], texttemplate="%{text}", textfont=dict(size=12, color=theme.INK),
            hovertemplate="%{y} vs %{x}<br>value: %{text}<br>correlation: %{z:.2f}<extra></extra>",
            colorbar=dict(title=dict(text="Correlation", side="right"), thickness=12, outlinewidth=0,
                          tickformat=".2f", tickfont=dict(size=11, color=theme.INK_2))))
        title = {"pearson": "Pearson correlation matrix", "spearman": "Spearman correlation matrix",
                 "covariance": "Covariance matrix (raw units)"}[kind]
        theme.style(fig, height=460, title=title + (" (log scale)" if log else ""), x_title="Feature", y_title="Feature")
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(showgrid=False)

        top = analytics.strongest_pairs(corr, 6)
        prows = [[f"{FEATURE_LABELS[p['a']]} / {FEATURE_LABELS[p['b']]}", fmt2(p["value"])] for p in top]
        t = top[0]
        text = (f"The strongest relationship is {FEATURE_LABELS[t['a']]} with {FEATURE_LABELS[t['b']]} "
                f"(r = {fmt2(t['value'])}): strikes that happen farther from the airport also happen higher up. "
                f"Speed tracks height and distance too, which fits planes climbing and accelerating after take-off. "
                f"Month and year are close to uncorrelated with the physical measurements. "
                + ("Covariances depend on the units, so compare the colors (correlation), not the raw numbers."
                   if kind == "covariance" else ""))
        n = np.array(res["n_pairs"], dtype=float)
        fig_n = go.Figure(go.Heatmap(
            z=n, x=labels, y=labels, colorscale=theme.BLUE_SCALE, xgap=2, ygap=2,
            text=[[f"{int(v):,}" for v in row] for row in n], texttemplate="%{text}", textfont=dict(size=11),
            hovertemplate="%{y} and %{x}: %{z:,.0f} rows<extra></extra>",
            colorbar=dict(title=dict(text="Rows", side="right"), thickness=12, outlinewidth=0, tickformat="~s")))
        theme.style(fig_n, height=380, title="Strikes available for each pair", x_title="Feature", y_title="Feature")
        fig_n.update_yaxes(autorange="reversed", showgrid=False)
        fig_n.update_xaxes(showgrid=False)
        return fig, observation(text), table(["Pair", "Correlation"], prows), fig_n

    @app.callback(Output("st-dist", "figure"), Output("st-dist-obs", "children"),
                  Input("st-group", "value"), Input("st-metric", "value"), Input("g-years", "value"))
    def _distance(group, metric, years):
        d = _dist(tuple(years), group)
        m = np.array(d["metrics"][metric])
        labels = [f"{g} ({n:,})" for g, n in zip(d["groups"], d["n"])]
        fig = go.Figure(go.Heatmap(
            z=m, x=d["groups"], y=labels, colorscale=theme.BLUE_SCALE, xgap=2, ygap=2,
            text=[[fmt2(v) for v in row] for row in m], texttemplate="%{text}", textfont=dict(size=11),
            hovertemplate="%{y} to %{x}: %{z:.2f}<extra></extra>",
            colorbar=dict(title=dict(text=metric, side="right"), thickness=12, outlinewidth=0, tickformat=".2f")))
        theme.style(fig, height=max(380, 46 * len(labels) + 140), title=f"{metric} distance between {GROUPS[group].lower()} averages",
                    x_title=GROUPS[group], y_title=GROUPS[group] + " (strikes)")
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(showgrid=False, tickangle=-30)
        gs = d["groups"]
        pairs = [(m[i, j], gs[i], gs[j]) for i in range(len(gs)) for j in range(i + 1, len(gs))]
        if not pairs:
            return fig, observation("Not enough groups with at least 200 strikes.")
        pairs.sort()
        near, far = pairs[0], pairs[-1]
        text = (f"With the {metric} metric the two most similar groups are {near[1]} and {near[2]} (distance "
                f"{fmt2(near[0])}); the most different are {far[1]} and {far[2]} ({fmt2(far[0])}). Euclidean, Manhattan and "
                "Chebyshev use the standardized units directly, cosine compares only the direction of the profile, and "
                "Mahalanobis also accounts for the correlations between features, so the ranking can change between metrics.")
        return fig, observation(text)
