"""
Tab - Data and bias. Objective 1 (data cleaning with pandas) and objective 2 (sources of bias, shuffled
random train/test split).

Author: Saamarth Attray (front end) and Zareena Yussouff (back end)
"""
import dash_bootstrap_components as dbc
import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

from backend import analytics
from dashboard import theme
from dashboard.components import (card, control, controls, fmt2, grid, kpi, observation, pvalue, radio, select,
                                  switch, table)
from dashboard.data import get_df, years_df

HEAD_COLS = ["INCIDENT_YEAR", "INCIDENT_MONTH", "STATE", "OPERATOR", "AIRCRAFT", "PHASE_OF_FLIGHT", "TIME_OF_DAY",
             "HEIGHT", "SPEED", "DISTANCE", "SPECIES_GROUP", "DAMAGE_LEVEL", "STRIKE_CAUSED_DAMAGE"]
STAT_COLS = ["HEIGHT", "SPEED", "DISTANCE", "NUM_ENGS", "AC_MASS", "NUM_STRUCK", "COST_REPAIRS_INFL_ADJ",
             "COST_OTHER_INFL_ADJ", "INCIDENT_MONTH", "INCIDENT_YEAR"]
TYPE_COLS = ["INCIDENT_YEAR", "INCIDENT_MONTH", "STATE", "OPERATOR", "AIRCRAFT", "TYPE_ENG", "PHASE_OF_FLIGHT",
             "TIME_OF_DAY", "SKY", "PRECIPITATION", "DAMAGE_LEVEL", "SPECIES", "SPECIES_GROUP", "STRIKE_CAUSED_DAMAGE",
             "HEIGHT", "SPEED", "DISTANCE", "NUM_ENGS", "AC_MASS", "NUM_STRUCK", "COST_REPAIRS_INFL_ADJ",
             "COST_OTHER_INFL_ADJ"]
REPORT_METRICS = {"outcome_reported": "Damage outcome reported", "height_reported": "Height reported",
                  "speed_reported": "Speed reported", "phase_reported": "Phase of flight reported"}


def layout():
    return html.Div([
        grid([
            card("How the data was cleaned", [html.Ul(className="notes", children=[
                html.Li("Types: dates parsed, strings trimmed, FAA letter codes decoded (engine type, damage level)."),
                html.Li("Missing values: kept as NaN. An unknown damage outcome is never coded as 'no damage'."),
                html.Li("Impossible values (negative height, zero speed) set to NaN."),
                html.Li("Models: median imputation plus a missing-value flag for HEIGHT, SPEED and DISTANCE."),
                html.Li("Cost columns (about 98% missing) are not imputed and are not used as model inputs."),
                html.Li("Engineered: damage flag, species group (11), season, total cost."),
            ])], subtitle="Method used for each kind of problem.", span=1),
            card("Missing values by column", [dcc.Graph(id="db-missing", config={"displaylogo": False})],
                 subtitle="Share of strikes in the selected years where the column is empty."),
            card("Cleaned data", [
                controls([
                    control("View", radio("db-view", [{"label": "Head (first rows)", "value": "head"},
                                                      {"label": "Summary statistics", "value": "stats"},
                                                      {"label": "Types and missing", "value": "types"}], "head")),
                    control("Rows (head view)", select("db-rows", [{"label": str(n), "value": n} for n in (5, 10, 20)], 10),
                            width="160px"),
                ]),
                html.Div(id="db-table"),
            ], subtitle="Switch the view; the table follows the year slider above.", span=2),
        ]),
        html.H4("Sources of bias", className="section-h"),
        grid([
            card("What fraction of each strike report is filled in", [
                controls([control("Show", dbc.Checklist(id="db-report", className="radio", inline=True,
                                                        options=[{"label": v, "value": k} for k, v in REPORT_METRICS.items()],
                                                        value=["outcome_reported", "height_reported"]))]),
                dcc.Graph(id="db-report-graph", config={"displaylogo": False}),
                html.Div(id="db-report-obs"),
            ], subtitle="Reports are voluntary and the fields filled in change over time, so what is missing is not random.",
                 span=2),
        ]),
        html.H4("Randomization: shuffled train / test split", className="section-h"),
        controls([
            control("Test share", dcc.Slider(id="db-test", min=0.1, max=0.5, step=0.05, value=0.2,
                                             marks={0.1: "0.10", 0.2: "0.20", 0.3: "0.30", 0.4: "0.40", 0.5: "0.50"}),
                    help="Share of strikes with a known outcome held out for testing."),
            control("Random seed", dbc.Input(id="db-seed", type="number", min=0, max=9999, step=1, value=42),
                    width="140px", help="Same seed = same shuffle."),
            control("Shuffle", switch("db-shuffle", "Shuffle before splitting", True), width="220px",
                    help="Off = split in time order: the first 80% of years train, the last 20% test."),
            control("Stratify", switch("db-strat", "Keep damage share equal", True), width="220px"),
        ]),
        html.Div(id="db-split-tiles", className="kpi-row"),
        grid([card("Do train and test look alike?", [dcc.Graph(id="db-split-graph", config={"displaylogo": False}),
                                                      html.Div(id="db-split-obs")], span=2)]),
    ])


def _fmt_cell(v):
    if isinstance(v, (float, np.floating)):
        return fmt2(v)
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)


def register(app):
    @app.callback(Output("db-missing", "figure"), Input("g-years", "value"))
    def _missing(years):
        d = years_df(years)
        pct = (d[TYPE_COLS].isna().mean() * 100).sort_values()
        fig = go.Figure(go.Bar(x=pct.values, y=pct.index, orientation="h", marker_color=theme.BLUE,
                               text=[fmt2(v, suffix="%") for v in pct.values], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: %{x:.2f}% missing<extra></extra>"))
        theme.style(fig, height=420, title="Missing values by column", x_title="Missing (%)", y_title="Column")
        fig.update_xaxes(range=[0, 115])
        fig.update_yaxes(showgrid=False)
        return fig

    @app.callback(Output("db-table", "children"), Input("db-view", "value"), Input("db-rows", "value"),
                  Input("g-years", "value"))
    def _table(view, rows, years):
        d = years_df(years)
        if view == "stats":
            desc = d[STAT_COLS].astype(float).describe().T
            heads = ["Column", "Count", "Mean", "Std", "Min", "25%", "Median", "75%", "Max"]
            body = [[name] + [f"{int(r['count']):,}"] + [fmt2(r[c]) for c in ("mean", "std", "min", "25%", "50%", "75%", "max")]
                    for name, r in desc.iterrows()]
            return table(heads, body, caption=f"Summary statistics, {len(d):,} strikes in the selected years.")
        if view == "types":
            body = [[c, str(d[c].dtype), f"{int(d[c].notna().sum()):,}", fmt2(d[c].isna().mean() * 100, suffix="%"),
                     f"{d[c].nunique():,}"] for c in TYPE_COLS]
            return table(["Column", "Type", "Non-null", "Missing", "Unique values"], body, align=["l", "l", "r", "r", "r"])
        head = d[HEAD_COLS].head(int(rows or 10))
        body = [[_fmt_cell(v) for v in row] for row in head.itertuples(index=False)]
        return table(HEAD_COLS, body, align=["r"] * len(HEAD_COLS),
                     caption=f"First {len(head)} rows of the cleaned table ({len(d):,} rows, {len(d.columns)} columns).")

    @app.callback(Output("db-report-graph", "figure"), Output("db-report-obs", "children"),
                  Input("db-report", "value"))
    def _reporting(metrics):
        b = analytics.reporting_bias(get_df())
        fig = go.Figure()
        for i, m in enumerate(metrics or []):
            fig.add_trace(go.Scatter(x=b["years"], y=[None if v is None else v * 100 for v in b[m]], mode="lines",
                                     name=REPORT_METRICS[m], line=dict(color=theme.SERIES[i % 8], width=2),
                                     hovertemplate=REPORT_METRICS[m] + " %{x}: %{y:.2f}%<extra></extra>"))
        theme.style(fig, height=340, legend=True, title="Share of strikes with the field reported, by year",
                    x_title="Incident year", y_title="Reported (%)")
        fig.update_yaxes(range=[0, 100])
        o = b["outcome_reported"]
        text = (f"The damage outcome is known for {fmt2(o[0] * 100, suffix='%')} of strikes in {b['years'][0]} but only "
                f"{fmt2(o[-1] * 100, suffix='%')} in {b['years'][-1]}. Overall {fmt2(b['unknown_outcome_share'] * 100, suffix='%')} "
                f"of outcomes are unknown and {fmt2(b['state_missing_share'] * 100, suffix='%')} have no state, so the "
                "damage rate describes reported strikes, not all strikes. Treating unknowns as 'no damage' would bias it low.")
        return fig, observation(text)

    @app.callback(Output("db-split-tiles", "children"), Output("db-split-graph", "figure"),
                  Output("db-split-obs", "children"),
                  Input("db-test", "value"), Input("db-seed", "value"), Input("db-shuffle", "value"),
                  Input("db-strat", "value"))
    def _split(test, seed, shuffle, strat):
        s = analytics.split_summary(get_df(), float(test or 0.2), int(seed if seed is not None else 42),
                                    bool(strat), bool(shuffle))
        tiles = [
            kpi("Training strikes", f"{s['n_train']:,}", "known outcome only"),
            kpi("Test strikes", f"{s['n_test']:,}", "held out"),
            kpi("Damage rate, train", theme.pct(s["damage_rate_train"]), accent=True),
            kpi("Damage rate, test", theme.pct(s["damage_rate_test"]), accent=True),
        ]
        fig = go.Figure()
        cats = ["Damage rate (%)", "Mean year - 2000"]
        fig.add_trace(go.Bar(x=cats, y=[s["damage_rate_train"] * 100, s["year_mean_train"] - 2000], name="Train",
                             marker_color=theme.BLUE, text=[fmt2(s["damage_rate_train"] * 100), fmt2(s["year_mean_train"] - 2000)],
                             textposition="outside"))
        fig.add_trace(go.Bar(x=cats, y=[s["damage_rate_test"] * 100, s["year_mean_test"] - 2000], name="Test",
                             marker_color=theme.ORANGE, text=[fmt2(s["damage_rate_test"] * 100), fmt2(s["year_mean_test"] - 2000)],
                             textposition="outside"))
        theme.style(fig, height=320, legend=True, title="Train vs test: damage rate and average year",
                    x_title="Statistic", y_title="Value (2 decimals)")
        fig.update_layout(barmode="group", bargap=0.35)
        fig.update_xaxes(showgrid=False)
        ks = s.get("ks_height")
        diff = abs(s["damage_rate_train"] - s["damage_rate_test"]) * 100
        if shuffle:
            text = (f"After a shuffled split the two parts match: damage rate differs by {fmt2(diff)} points and the average "
                    f"year by {fmt2(abs(s['year_mean_train'] - s['year_mean_test']))} years. A Kolmogorov-Smirnov test on "
                    f"HEIGHT gives p = {pvalue(ks['p_value']) if ks else 'n/a'}, so there is no sign the parts differ.")
        else:
            text = (f"Without shuffling, the test set is the newest strikes: its average year is "
                    f"{fmt2(s['year_mean_test'], suffix='')} against {fmt2(s['year_mean_train'])} for training, and the damage "
                    f"rate differs by {fmt2(diff)} points. HEIGHT distributions differ too (KS p = "
                    f"{pvalue(ks['p_value']) if ks else 'n/a'}). That is sampling bias, which is why we shuffle.")
        return tiles, fig, observation(text)
