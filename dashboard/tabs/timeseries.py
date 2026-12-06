"""
Tab - Time series. Objective 6: monthly series, ACF and PACF correlogram, stationarity, seasonal decomposition.
The data are daily-dated strike reports, so counting strikes per month gives a real time series (300 months).

Author: Saamarth Attray (front end) and Zareena Yussouff (back end)
"""
from functools import lru_cache

import plotly.graph_objects as go
from dash import Input, Output, dcc, html
from plotly.subplots import make_subplots

from backend import analytics
from dashboard import theme
from dashboard.components import card, control, controls, fmt2, grid, kpi, observation, pvalue, radio, select
from dashboard.data import get_df


def layout():
    return html.Div([
        controls([
            control("Series", select("ts-kind", [{"label": v, "value": k} for k, v in analytics.SERIES_KINDS.items()],
                                     "strikes"), width="260px"),
            control("Transform", select("ts-how", [{"label": v, "value": k} for k, v in analytics.TRANSFORMS.items()],
                                        "none"), width="260px",
                    help="Differencing removes trend (lag 1) or the yearly cycle (lag 12) before the ACF is computed."),
            control("Lags shown", dcc.Slider(id="ts-lags", min=12, max=60, step=6, value=36,
                                             marks={12: "12", 24: "24", 36: "36", 48: "48", 60: "60"})),
            control("Decomposition", radio("ts-model", [{"label": "Additive", "value": "additive"},
                                                        {"label": "Multiplicative", "value": "multiplicative"}], "additive"),
                    width="240px"),
        ]),
        html.Div(id="ts-tiles", className="kpi-row"),
        grid([
            card("Monthly series", [dcc.Graph(id="ts-line", config={"displaylogo": False})], span=2,
                 subtitle="One value per calendar month inside the selected years (2025 holds only 16 strikes and is left out)."),
            card("Autocorrelation function (ACF) correlogram", [dcc.Graph(id="ts-acf", config={"displaylogo": False})],
                 subtitle="Bars outside the shaded band are significantly different from zero (95%)."),
            card("Partial autocorrelation (PACF)", [dcc.Graph(id="ts-pacf", config={"displaylogo": False})]),
            card("What the correlogram says", [html.Div(id="ts-obs")], span=2),
            card("Seasonal decomposition", [dcc.Graph(id="ts-decomp", config={"displaylogo": False})], span=2,
                 subtitle="Observed = trend + seasonal + residual (or the product, if multiplicative). Period = 12 months."),
        ]),
    ])


@lru_cache(maxsize=32)
def _series(kind, y0, y1):
    return analytics.monthly_series(get_df(), kind, (y0, y1))


def _bars(values, band, title, y_title):
    lags = list(range(len(values)))
    fig = go.Figure()
    fig.add_hrect(y0=-band, y1=band, fillcolor=theme.GRID, opacity=0.8, line_width=0)
    colors = [theme.BLUE if abs(v) > band or i == 0 else theme.NEUTRAL for i, v in enumerate(values)]
    fig.add_trace(go.Bar(x=lags, y=values, marker_color=colors, name="Autocorrelation", width=0.35,
                         hovertemplate="lag %{x}: %{y:.2f}<extra></extra>"))
    theme.style(fig, height=320, title=title, x_title="Lag (months)", y_title=y_title)
    fig.update_xaxes(dtick=6, showgrid=False)
    fig.update_yaxes(range=[-1.05, 1.05])
    return fig


def register(app):
    @app.callback(Output("ts-tiles", "children"), Output("ts-line", "figure"), Output("ts-acf", "figure"),
                  Output("ts-pacf", "figure"), Output("ts-obs", "children"), Output("ts-decomp", "figure"),
                  Input("ts-kind", "value"), Input("ts-how", "value"), Input("ts-lags", "value"),
                  Input("ts-model", "value"), Input("g-years", "value"))
    def _update(kind, how, lags, model, years):
        y0, y1 = int(years[0]), min(int(years[1]), 2024)
        if y1 - y0 < 4:
            msg = "Choose at least five years on the year slider."
            e = theme.empty_figure(msg, 320)
            return [kpi("Months", "n/a")], e, e, e, observation(msg), e
        s = _series(kind, y0, y1)
        info = analytics.acf_summary(s, int(lags), how)
        label = analytics.SERIES_KINDS[kind]
        fig_line = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines", line=dict(color=theme.BLUE, width=2),
                                        name=label, hovertemplate="%{x|%b %Y}: %{y:.2f}<extra></extra>"))
        theme.style(fig_line, height=320, title=label + f", {y0}-{y1}", x_title="Month", y_title=label, legend=True)
        fig_acf = _bars(info["acf"], info["band"], "ACF correlogram", "Autocorrelation")
        fig_pacf = _bars(info["pacf"], info["band"], "PACF correlogram", "Partial autocorrelation")
        adf, lb = info["adf"], info["ljung_box"][-1]
        tiles = [
            kpi("Months analysed", f"{info['n']:,}", f"after '{analytics.TRANSFORMS[how].lower()}'"),
            kpi("ADF test p-value", pvalue(adf["p_value"]), "stationary" if adf["stationary_at_5pct"] else "not stationary",
                accent=True, badge=fmt2(adf["statistic"])),
            kpi("Ljung-Box p-value", pvalue(lb["p_value"]), f"lag {lb['lag']}: autocorrelation present" if lb["p_value"] < 0.05
                else f"lag {lb['lag']}: looks like white noise"),
            kpi("ACF at lag 12", fmt2(info["acf"][12]) if len(info["acf"]) > 12 else "n/a", "same month, one year earlier"),
        ]
        a = info["acf"]
        sig = [i for i in range(1, len(a)) if abs(a[i]) > info["band"]]
        text = (f"{fmt2(len([i for i in sig]))} of {len(a) - 1} lags are outside the 95% band. "
                f"The lag-1 autocorrelation is {fmt2(a[1])}, so a month resembles the one before it"
                + (f", and the lag-12 value of {fmt2(a[12])} shows the yearly cycle (peak in late summer and fall)." if len(a) > 12 else ".")
                + f" The ADF test gives p = {pvalue(adf['p_value'])}: the series is "
                + ("stationary." if adf["stationary_at_5pct"] else "not stationary (the long-run upward trend). Try a difference.")
                + " The PACF shows how much of each lag remains after the shorter lags are accounted for.")
        try:
            dec = analytics.decompose_series(s, model if (model == "additive" or (s > 0).all()) else "additive")
        except ValueError:
            dec = None
        if dec is None:
            fig_dec = theme.empty_figure("Not enough months to decompose", 320)
        else:
            fig_dec = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                                    subplot_titles=("Observed", "Trend", "Seasonal", "Residual"))
            dates = dec["dates"]
            for r, (key, color) in enumerate([("observed", theme.BLUE), ("trend", theme.ORANGE),
                                              ("seasonal", theme.AQUA), ("resid", theme.MAGENTA)], start=1):
                fig_dec.add_trace(go.Scatter(x=dates, y=dec[key], mode="lines", line=dict(color=color, width=1.6),
                                             name=key.capitalize(), hovertemplate="%{x}: %{y:.2f}<extra></extra>"), row=r, col=1)
            theme.style(fig_dec, height=620, legend=True, title=f"{dec['model'].capitalize()} decomposition of {label.lower()}",
                        x_title=None, y_title=None)
            fig_dec.update_xaxes(title_text="Month", row=4, col=1)
            for r, t in enumerate(["Count", "Trend", "Seasonal effect", "Residual"], start=1):
                fig_dec.update_yaxes(title_text=t, row=r, col=1)
            fig_dec.update_annotations(font=dict(size=12, color=theme.INK_2))
            text += f" Seasonality explains about {fmt2(dec['seasonal_strength'] * 100, suffix='%')} of the variation left after the trend."
        return tiles, fig_line, fig_acf, fig_pacf, observation(text), fig_dec
