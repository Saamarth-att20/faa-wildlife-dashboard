"""
FAA Wildlife Strikes dashboard - entry point (Dash + dash-bootstrap-components).
CS/STAT 3654 term project (Front End: Saamarth Attray, Back End: Zareena Yussouff).

Run locally:   python app.py            (http://127.0.0.1:8050)
Production:    gunicorn app:server      (see Dockerfile)

Layout: navbar (logo, badges, download menu) -> global year slider -> dbc.Tabs. Each tab is built when it is
opened. The global year slider (id g-years) slices the data for the analysis tabs.
"""
import os

import dash_bootstrap_components as dbc
from dash import Dash, Input, Output, dcc, html

from dashboard import theme
from dashboard.components import fmt2
from dashboard.data import damage_rate, get_df, get_extra, get_results, years_df
from dashboard.tabs import (classify, clustering, databias, decomp, hypothesis, modeling, overview, regression, risk,
                            statistics, timeseries, trends)

app = Dash(__name__, title="Wildlife strikes on aircraft", suppress_callback_exceptions=True,
                      meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}])
server = app.server  # gunicorn entry point

# (tab id, label, module, learning objective shown as a tooltip)
TABS = [
    ("overview", "Overview", overview, "EDA: map, damage levels, feature explorer"),
    ("trends", "Trends", trends, "EDA: strikes over time, filter by state and species"),
    ("risk", "Risk factors", risk, "EDA: which conditions go with damage"),
    ("data", "Data and bias", databias, "Objectives 1-2: cleaning, bias, shuffled train/test split"),
    ("stats", "Statistics", statistics, "Objective 5: covariance, correlation, distance metrics"),
    ("time", "Time series", timeseries, "Objective 6: ACF / PACF correlogram, decomposition"),
    ("hyp", "Hypothesis tests", hypothesis, "Objective 7: t-test, F-test, ANOVA"),
    ("reg", "Regression", regression, "Objective 8: L1 / L2 / elastic net, VIF"),
    ("pca", "PCA / SVD and outliers", decomp, "Objective 12: SVD, condition number, outliers"),
    ("clf", "Classification", classify, "Objectives 9-10: KNN, tree, Naive Bayes, LDA, CV, ROC"),
    ("clu", "Clustering", clustering, "Objective 11: k-means, GMM / EM"),
    ("model", "More models", modeling, "Random forest, PCA / LDA, permutation tests, normality"),
]
MODULES = {tab_id: module for tab_id, _, module, _ in TABS}

_df = get_df()
YEAR_MIN, YEAR_MAX = int(_df["INCIDENT_YEAR"].min()), int(_df["INCIDENT_YEAR"].max())
DEFAULT_YEARS = [YEAR_MIN, min(YEAR_MAX, 2024)]

navbar = dbc.Navbar(
    dbc.Container([
        html.Div(className="d-flex align-items-center", children=[
            html.Img(src="/assets/logo.png", height="38px", alt="logo", className="me-2"),
            html.Div([html.H1("Wildlife strikes on aircraft", className="brand-title"),
                      html.H6("FAA National Wildlife Strike Database, 2000-2024", className="brand-sub")]),
        ]),
        html.Div(className="d-flex align-items-center gap-2", children=[
            dbc.Badge(f"{len(_df):,} strikes", color="primary", pill=True, id="badge-n"),
            dbc.Badge(f"Damage rate {fmt2(damage_rate(_df) * 100, suffix='%')}", color="warning", text_color="dark", pill=True, id="badge-rate"),
            dbc.Tooltip("Total reported strikes in the cleaned table.", target="badge-n"),
            dbc.Tooltip("Share of strikes with a known outcome that caused damage.", target="badge-rate"),
            dbc.DropdownMenu(label="Download", color="secondary", size="sm", align_end=True, children=[
                dbc.DropdownMenuItem("Cleaned data, selected years (CSV, up to 100,000 rows)", id="dl-csv"),
                dbc.DropdownMenuItem("Model results (JSON)", id="dl-model"),
                dbc.DropdownMenuItem("Classification and clustering results (JSON)", id="dl-extra"),
            ]),
        ]),
    ], fluid=True),
    color="white", className="app-navbar", sticky="top",
)

slice_card = dbc.Card(dbc.CardBody([
    dbc.Row([
        dbc.Col([html.H6("Slice the data by year", className="mb-1"),
                 html.Small("Applies to Data and bias, Statistics, Time series, Hypothesis tests, Regression and PCA / SVD. "
                            "Drag either end; every plot on those tabs updates.", className="text-muted")], md=4),
        dbc.Col(dcc.RangeSlider(id="g-years", min=YEAR_MIN, max=YEAR_MAX, step=1, value=DEFAULT_YEARS,
                                marks={y: str(y) for y in range(YEAR_MIN, YEAR_MAX + 1, 4)},
                                tooltip={"placement": "bottom", "always_visible": False}), md=6),
        dbc.Col(html.Div(id="g-count", className="text-end fw-semibold"), md=2),
    ], className="align-items-center g-2")
]), className="mb-3 slice-card")

app.layout = html.Div([
    navbar,
    dbc.Container([
        html.H5("Which conditions turn a bird strike into damage?", className="page-q"),
        slice_card,
        dbc.Tabs(id="main-tabs", active_tab="overview", className="main-tabs",
                 children=[dbc.Tab(label=label, tab_id=tab_id) for tab_id, label, _, _ in TABS]),
        html.Main(id="tab-body", className="tab-body"),
        html.Footer("Data: FAA Wildlife Strike Database. Damage rate = damaging strikes / strikes with a known outcome. "
                    "All decimals are shown with two digits.", className="footer"),
        dcc.Download(id="download"),
    ], fluid=True, className="page"),
])


@app.callback(Output("tab-body", "children"), Input("main-tabs", "active_tab"))
def _render(tab):
    return MODULES[tab].layout()


@app.callback(Output("g-count", "children"), Input("g-years", "value"))
def _count(years):
    d = years_df(years)
    return f"{len(d):,} strikes, {years[0]}-{years[1]}"


@app.callback(Output("download", "data"), Input("dl-csv", "n_clicks"), Input("dl-model", "n_clicks"),
              Input("dl-extra", "n_clicks"), Input("g-years", "value"), prevent_initial_call=True)
def _download(n_csv, n_model, n_extra, years):
    from dash import ctx
    trig = ctx.triggered_id
    if trig == "dl-csv":
        d = years_df(years)
        d = d.sample(min(len(d), 100_000), random_state=1) if len(d) > 100_000 else d
        return dcc.send_data_frame(d.to_csv, f"faa_strikes_{years[0]}_{years[1]}.csv", index=False)
    if trig == "dl-model" and get_results() is not None:
        import json
        return dcc.send_string(json.dumps(get_results()), "model_results.json")
    if trig == "dl-extra" and get_extra() is not None:
        import json
        return dcc.send_string(json.dumps(get_extra()), "extra_results.json")
    from dash import no_update
    return no_update


for _, module in MODULES.items():
    module.register(app)

if __name__ == "__main__":
    app.run(debug=os.environ.get("DEBUG") == "1", host="0.0.0.0", port=int(os.environ.get("PORT", 8050)))
