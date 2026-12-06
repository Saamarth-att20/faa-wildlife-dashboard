"""
Tab - Regression and regularization. Objective 8: OLS, Ridge (L2), Lasso (L1) and elastic net, coefficients,
multicollinearity (VIF), and the coefficient / error path over the penalty strength.

Author: Saamarth Attray (front end) and Zareena Yussouff (back end)
"""
from functools import lru_cache

import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

from backend import analytics
from dashboard import theme
from dashboard.components import card, control, controls, fmt2, grid, kpi, observation, radio, select, table
from dashboard.data import years_df

TARGETS = {k: v for k, v in analytics.REG_TARGETS.items()}
FEATURE_LABELS = {"HEIGHT": "Height", "SPEED": "Speed", "DISTANCE": "Distance", "NUM_ENGS": "Engines",
                  "AC_MASS": "Aircraft mass", "NUM_STRUCK": "Animals struck", "INCIDENT_MONTH": "Month",
                  "INCIDENT_YEAR": "Year"}


def layout():
    return html.Div([
        controls([
            control("Predict", select("rg-target", [{"label": v, "value": k} for k, v in TARGETS.items()], "HEIGHT"),
                    width="260px", help="The other numeric columns are the predictors (standardized)."),
            control("Method", radio("rg-method", [{"label": v, "value": k} for k, v in analytics.REG_MODELS.items()],
                                    "lasso")),
        ]),
        controls([
            control("Penalty strength alpha (log scale)", dcc.Slider(
                id="rg-alpha", min=-4, max=1, step=0.25, value=-2,
                marks={-4: "0.0001", -3: "0.001", -2: "0.01", -1: "0.1", 0: "1", 1: "10"}),
                help="Larger alpha shrinks the coefficients more. Ignored by OLS."),
            control("L1 share (elastic net)", dcc.Slider(id="rg-l1", min=0.1, max=0.9, step=0.1, value=0.5,
                                                         marks={0.1: "0.1", 0.5: "0.5", 0.9: "0.9"}),
                    help="0 = pure ridge, 1 = pure lasso."),
        ]),
        html.Div(id="rg-tiles", className="kpi-row"),
        grid([
            card("Coefficients", [dcc.Graph(id="rg-coef", config={"displaylogo": False})],
                 subtitle="Standardized coefficients: change in the target per one standard deviation of the predictor."),
            card("Multicollinearity: VIF", [dcc.Graph(id="rg-vif", config={"displaylogo": False})],
                 subtitle="VIF above 5 suggests overlap between predictors, above 10 is serious."),
            card("Regularization path", [dcc.Graph(id="rg-path", config={"displaylogo": False})],
                 subtitle="Coefficients shrink as alpha grows; the dashed line is the alpha you chose."),
            card("Test error vs. alpha", [dcc.Graph(id="rg-rmse", config={"displaylogo": False})],
                 subtitle="Root mean squared error on the held-out 20%."),
            card("Predicted vs. actual", [dcc.Graph(id="rg-pred", config={"displaylogo": False})],
                 subtitle="1,500 held-out strikes. Points on the dashed line are perfect predictions."),
            card("Reading the result", [html.Div(id="rg-obs")]),
        ]),
    ])


@lru_cache(maxsize=64)
def _fit(years, target, method, alpha, l1):
    return analytics.fit_regression(years_df(list(years)), target, method, alpha, l1)


@lru_cache(maxsize=16)
def _vif(years, target):
    return analytics.vif_table(years_df(list(years)), target)


@lru_cache(maxsize=16)
def _path(years, target, method, l1):
    return analytics.regression_path(years_df(list(years)), target, method if method != "ols" else "ridge", l1)


def register(app):
    @app.callback(
        Output("rg-tiles", "children"), Output("rg-coef", "figure"), Output("rg-vif", "figure"),
        Output("rg-path", "figure"), Output("rg-rmse", "figure"), Output("rg-pred", "figure"), Output("rg-obs", "children"),
        Input("rg-target", "value"), Input("rg-method", "value"), Input("rg-alpha", "value"), Input("rg-l1", "value"),
        Input("g-years", "value"))
    def _update(target, method, alpha_exp, l1, years):
        years = tuple(years)
        alpha = float(10 ** alpha_exp)
        fit = _fit(years, target, method, round(alpha, 8), float(l1))
        vif = _vif(years, target)
        path = _path(years, target, method, float(l1))
        labels = [FEATURE_LABELS[f] for f in fit["features"]]
        coefs = np.array(fit["coefficients"])

        tiles = [
            kpi("R-squared, test", fmt2(fit["r2_test"]), f"train {fmt2(fit['r2_train'])}", accent=True),
            kpi("RMSE, test", fmt2(fit["rmse_test"]), fit["target_label"]),
            kpi("Coefficients at zero", f"{fit['n_zero']}", f"of {len(coefs)} (L1 sets some exactly to zero)"),
            kpi("Strikes used", f"{fit['n_train'] + fit['n_test']:,}", "complete rows, 30,000 max"),
        ]
        order = np.argsort(np.abs(coefs))
        colors = [theme.ORANGE if c < 0 else theme.BLUE for c in coefs[order]]
        fig_c = go.Figure(go.Bar(y=[labels[i] for i in order], x=coefs[order], orientation="h", marker_color=colors,
                                 text=[fmt2(c) for c in coefs[order]], textposition="outside", cliponaxis=False,
                                 hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
        theme.style(fig_c, height=360, title=f"{analytics.REG_MODELS[method]} coefficients (alpha = {fmt2(alpha)})",
                    x_title="Standardized coefficient", y_title="Predictor")
        fig_c.update_yaxes(showgrid=False)

        v = np.array(vif["vif"])
        fig_v = go.Figure(go.Bar(y=[FEATURE_LABELS[f] for f in vif["features"]], x=v, orientation="h", marker_color=theme.BLUE,
                                 text=[fmt2(x) for x in v], textposition="outside", cliponaxis=False,
                                 hovertemplate="%{y}: VIF %{x:.2f}<extra></extra>"))
        for t_, name in ((5, "5"), (10, "10")):
            fig_v.add_vline(x=t_, line=dict(color=theme.MUTED, width=1, dash="dash"), annotation_text=name,
                            annotation_position="top")
        theme.style(fig_v, height=360, title="Variance inflation factor", x_title="VIF", y_title="Predictor")
        fig_v.update_xaxes(range=[0, max(11, v.max() * 1.25)])
        fig_v.update_yaxes(showgrid=False)

        alphas = np.array(path["alphas"])
        fig_p = go.Figure()
        pc = np.array(path["coefs"])
        for i, f in enumerate(path["features"]):
            fig_p.add_trace(go.Scatter(x=alphas, y=pc[:, i], mode="lines", name=FEATURE_LABELS[f],
                                       line=dict(color=theme.SERIES[i % 8], width=2),
                                       hovertemplate=FEATURE_LABELS[f] + ": alpha %{x:.4f}, coef %{y:.2f}<extra></extra>"))
        fig_p.add_vline(x=alpha, line=dict(color=theme.INK, width=1.5, dash="dash"))
        theme.style(fig_p, height=360, legend=True, title="Coefficient path", x_title="alpha (log scale)",
                    y_title="Standardized coefficient")
        fig_p.update_xaxes(type="log")
        fig_r = go.Figure(go.Scatter(x=alphas, y=path["rmse_test"], mode="lines+markers", line=dict(color=theme.BLUE, width=2),
                                     marker=dict(size=6), name="Test RMSE", hovertemplate="alpha %{x:.4f}: RMSE %{y:.2f}<extra></extra>"))
        fig_r.add_trace(go.Scatter(x=[path["best_alpha"]], y=[min(path["rmse_test"])], mode="markers", name="Best alpha",
                                   marker=dict(size=13, color=theme.ORANGE, line=dict(color=theme.SURFACE, width=2))))
        fig_r.add_vline(x=alpha, line=dict(color=theme.INK, width=1.5, dash="dash"))
        theme.style(fig_r, height=360, legend=True, title="Held-out error vs. alpha", x_title="alpha (log scale)", y_title="Test RMSE")
        fig_r.update_xaxes(type="log")

        y, p = np.array(fit["y_test"]), np.array(fit["pred_test"])
        lo, hi = float(min(y.min(), p.min())), float(max(y.max(), p.max()))
        fig_s = go.Figure()
        fig_s.add_trace(go.Scatter(x=y, y=p, mode="markers", name="Held-out strikes", marker=dict(size=5, color=theme.BLUE, opacity=0.4),
                                   hovertemplate="actual %{x:.2f}, predicted %{y:.2f}<extra></extra>"))
        fig_s.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect fit", line=dict(color=theme.MUTED, dash="dash", width=1.5)))
        theme.style(fig_s, height=360, legend=True, title="Predicted vs. actual", x_title="Actual " + fit["target_label"],
                    y_title="Predicted")

        top = labels[int(np.argmax(np.abs(coefs)))]
        high = [FEATURE_LABELS[f] for f, x in zip(vif["features"], v) if x > 5]
        text = (f"The model explains {fmt2(fit['r2_test'] * 100, suffix='%')} of the variance in held-out strikes. The largest "
                f"coefficient belongs to {top}. "
                + (f"The L1 penalty has set {fit['n_zero']} coefficient(s) exactly to zero. " if method in ("lasso", "enet") and fit["n_zero"] else "")
                + ("No predictor has a VIF above 5, so multicollinearity is not a problem here. " if not high else
                   f"VIF above 5 for {', '.join(high)}: those predictors overlap. ")
                + f"Test error is lowest near alpha = {fmt2(path['best_alpha'])}, and the penalties change little because the "
                  "predictors are not strongly collinear and there are many rows.")
        return tiles, fig_c, fig_v, fig_p, fig_r, fig_s, observation(text)
