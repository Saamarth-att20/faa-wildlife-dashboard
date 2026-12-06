"""
Tab - Hypothesis tests. Objective 7: two-sample t-test, F-test for equal variances, and one-way ANOVA F-test,
each with stated hypotheses, statistic, p-value and conclusion. Computed live on the selected years.

Author: Saamarth Attray (front end) and Zareena Yussouff (back end)
"""
import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

from backend import analytics
from dashboard import theme
from dashboard.components import (card, conclusion_badge, control, controls, fmt2, grid, kpi, observation, pvalue,
                                  radio, select, switch, table)
from dashboard.data import years_df

FEATURES = {"HEIGHT": "Height above ground (ft)", "SPEED": "Speed (knots)", "DISTANCE": "Distance from airport (nm)",
            "NUM_STRUCK": "Animals struck (estimated)", "AC_MASS": "Aircraft mass class", "NUM_ENGS": "Number of engines"}
GROUP_COLS = {"STRIKE_CAUSED_DAMAGE": "Damage outcome", "TIME_OF_DAY": "Time of day", "SEASON": "Season",
              "SPECIES_GROUP": "Species group", "PHASE_OF_FLIGHT": "Phase of flight", "TYPE_ENG": "Engine type"}
TESTS = {"t": "t-test (compare means)", "f": "F-test (compare variances)", "anova": "ANOVA F-test (3+ groups)"}


def layout():
    return html.Div([
        controls([
            control("Test", radio("hy-test", [{"label": v, "value": k} for k, v in TESTS.items()], "t", inline=True)),
        ]),
        controls([
            control("Measure", select("hy-feature", [{"label": v, "value": k} for k, v in FEATURES.items()], "HEIGHT"),
                    width="280px"),
            control("Compare by", select("hy-group", [{"label": v, "value": k} for k, v in GROUP_COLS.items()],
                                         "STRIKE_CAUSED_DAMAGE"), width="220px"),
            control("Group A", select("hy-a", [], None), width="200px"),
            control("Group B", select("hy-b", [], None), width="200px"),
        ]),
        controls([
            control("Significance level (alpha)", dcc.Slider(id="hy-alpha", min=0.01, max=0.10, step=0.01, value=0.05,
                                                             marks={0.01: "0.01", 0.05: "0.05", 0.10: "0.10"}),
                    help="Reject H0 when the p-value is below alpha."),
            control("Scale", switch("hy-log", "log(1 + x) (skewed measures)", True), width="280px"),
            control("Variances", switch("hy-eqvar", "Assume equal variances (t-test)", False), width="300px",
                    help="Off = Welch's t-test, which does not need equal variances."),
        ]),
        html.Div(id="hy-tiles", className="kpi-row"),
        grid([
            card("Hypotheses and result", [html.Div(id="hy-result")], span=1),
            card("The two samples", [dcc.Graph(id="hy-graph", config={"displaylogo": False})],
                 subtitle="Overlaid, density-scaled histograms (or box plots for ANOVA)."),
            card("Reading the result", [html.Div(id="hy-obs")], span=2),
        ]),
    ])


def _options(df, col):
    labels = analytics._group_labels(df, col).dropna()
    counts = labels.value_counts()
    return [str(g) for g in counts.index if counts[g] >= 30], counts


def register(app):
    @app.callback(Output("hy-a", "options"), Output("hy-a", "value"), Output("hy-b", "options"), Output("hy-b", "value"),
                  Input("hy-group", "value"), Input("g-years", "value"))
    def _groups(col, years):
        d = years_df(years)
        names, counts = _options(d, col)
        opts = [{"label": f"{g} ({counts[g]:,})", "value": g} for g in names]
        if col == "STRIKE_CAUSED_DAMAGE":
            a, b = "Damage", "No damage"
        elif col == "TIME_OF_DAY":
            a, b = "Night", "Day"
        else:
            a, b = (names + [None, None])[:2]
        return opts, a, opts, b

    @app.callback(Output("hy-tiles", "children"), Output("hy-result", "children"), Output("hy-graph", "figure"),
                  Output("hy-obs", "children"),
                  Input("hy-test", "value"), Input("hy-feature", "value"), Input("hy-group", "value"),
                  Input("hy-a", "value"), Input("hy-b", "value"), Input("hy-alpha", "value"), Input("hy-log", "value"),
                  Input("hy-eqvar", "value"), Input("g-years", "value"))
    def _test(test, feature, col, a, b, alpha, log, eqvar, years):
        d = years_df(years)
        log = bool(log)
        if test == "anova":
            names, counts = _options(d, col)
            groups = names[:8]
            r = analytics.anova(d, feature, col, groups, log, alpha)
        elif not a or not b or a == b:
            return [], observation("Pick two different groups."), theme.empty_figure("Pick two different groups", 320), ""
        elif test == "t":
            r = analytics.ttest(d, feature, col, a, b, log, bool(eqvar), alpha)
        else:
            r = analytics.f_test_variance(d, feature, col, a, b, log, alpha)
        if "error" in r:
            return [], observation(r["error"]), theme.empty_figure(r["error"], 320), ""

        scale_txt = " (log1p)" if r["log"] else ""
        tiles = [kpi("Statistic", fmt2(r["statistic"]), r["test"]),
                 kpi("p-value", pvalue(r["p_value"]), f"alpha = {fmt2(r['alpha'])}", accent=True),
                 kpi("Decision", "Reject H0" if r["reject_h0"] else "Fail to reject H0", f"at alpha = {fmt2(r['alpha'])}")]
        rows = [["Test", r["test"]], ["Statistic", fmt2(r["statistic"])], ["p-value", pvalue(r["p_value"]) + (
            f" ({r['p_value']:.2e})" if r["p_value"] < 0.01 else "")]]
        if test == "t":
            rows += [["Degrees of freedom", fmt2(r["dof"])], [f"Mean, {a}", fmt2(r["mean_a"])], [f"Mean, {b}", fmt2(r["mean_b"])],
                     ["Difference", fmt2(r["diff"])], ["95% CI of difference", f"[{fmt2(r['ci_low'])}, {fmt2(r['ci_high'])}]"],
                     ["Cohen's d", fmt2(r["cohens_d"])], ["n", f"{r['n_a']:,} / {r['n_b']:,}"]]
        elif test == "f":
            rows += [["Variance, " + a, fmt2(r["var_a"])], ["Variance, " + b, fmt2(r["var_b"])],
                     ["Degrees of freedom", f"{r['dfn']:,} / {r['dfd']:,}"]]
        else:
            rows += [["Degrees of freedom", f"{r['dfn']:,} / {r['dfd']:,}"], ["Eta squared", fmt2(r["eta_squared"])],
                     ["Groups", ", ".join(g["group"] for g in r["groups"])]]
        result = html.Div([
            html.P([html.Strong("H0: "), r["h0"] + "."], className="mb-1"),
            html.P([html.Strong("H1: "), r["h1"] + "."], className="mb-2"),
            table(["Quantity", "Value"], rows, align=["l", "r"]),
            conclusion_badge(r["reject_h0"]),
        ])

        # figure
        x_all = d[[feature, col]].dropna()
        lab = analytics._group_labels(x_all, col)
        vals = x_all[feature].astype(float)
        if log and feature in analytics.SKEWED:
            vals = np.log1p(vals)
        fig = go.Figure()
        if test == "anova":
            for i, g in enumerate(r["groups"]):
                v = vals[lab == g["group"]]
                fig.add_trace(go.Box(y=v.sample(min(len(v), 3000), random_state=1), name=g["group"], boxmean=True,
                                     marker_color=theme.SERIES[i % 8], line=dict(width=1.5)))
            theme.style(fig, height=360, legend=False, title=f"{FEATURES[feature]}{scale_txt} by {GROUP_COLS[col].lower()}",
                        x_title=GROUP_COLS[col], y_title=FEATURES[feature] + scale_txt)
        else:
            va, vb = vals[lab == a], vals[lab == b]
            lo, hi = np.percentile(np.concatenate([va, vb]), [0.5, 99.5])
            bins = dict(start=float(lo), end=float(hi), size=float((hi - lo) / 40) or 1.0)
            for name, v, color in ((a, va, theme.BLUE), (b, vb, theme.ORANGE)):
                fig.add_trace(go.Histogram(x=v, xbins=bins, histnorm="probability density", name=f"{name} (n={len(v):,})",
                                           marker_color=color, opacity=0.6,
                                           hovertemplate=name + ": %{x:.2f}, density %{y:.4f}<extra></extra>"))
                fig.add_vline(x=float(v.mean()), line=dict(color=color, width=2, dash="solid"))
            fig.update_layout(barmode="overlay")
            theme.style(fig, height=380, legend=True, title=f"{FEATURES[feature]}{scale_txt}: {a} vs {b}",
                        x_title=FEATURES[feature] + scale_txt, y_title="Density")
            fig.update_layout(legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.28, yanchor="top"))
        # observation
        verdict = "reject" if r["reject_h0"] else "fail to reject"
        text = (f"At alpha = {fmt2(r['alpha'])} we {verdict} H0 (p {('= ' + pvalue(r['p_value'])) if r['p_value'] >= 0.01 else pvalue(r['p_value'])}). ")
        if test == "t":
            text += (f"The mean of {FEATURES[feature].split(' (')[0].lower()}{scale_txt} is {fmt2(r['mean_a'])} for {a} and "
                     f"{fmt2(r['mean_b'])} for {b}, a difference of {fmt2(r['diff'])} (Cohen's d = {fmt2(r['cohens_d'])}, "
                     f"{'a small' if abs(r['cohens_d']) < 0.5 else 'a medium to large'} effect). With this many strikes tiny "
                     "differences become significant, so read the effect size next to the p-value.")
        elif test == "f":
            text += (f"The variance ratio is {fmt2(r['statistic'])}: the spread is "
                     f"{'larger' if r['statistic'] > 1 else 'smaller'} for {a} than for {b}. A significant F-test is also the "
                     "reason Welch's t-test (unequal variances) is the safer default for the t-test.")
        else:
            text += (f"The group means are not all equal" if r["reject_h0"] else "No evidence that the group means differ")
            text += f"; group membership explains {fmt2(r['eta_squared'] * 100, suffix='%')} of the variance (eta squared)."
        return tiles, result, fig, observation(text)
