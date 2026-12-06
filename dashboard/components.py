"""
Reusable layout pieces, built from dash-bootstrap-components (cards, grid, tooltips, badges, spinners).

Author: Saamarth Attray

Every float shown to the user goes through fmt2() / theme.pct(): two digits after the decimal point.
"""
import itertools
import math

import dash_bootstrap_components as dbc
from dash import dcc, html

_ids = itertools.count(1)


def fmt2(value, prefix: str = "", suffix: str = "") -> str:
    """Two-digit precision. Very large / small magnitudes switch to scientific notation (still 2 digits)."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    a = abs(float(value))
    if a != 0 and (a >= 1e6 or a < 1e-3):
        return f"{prefix}{value:.2e}{suffix}"
    return f"{prefix}{value:,.2f}{suffix}"


def pvalue(p) -> str:
    if p is None:
        return "n/a"
    return "< 0.01" if p < 0.01 else f"{p:.2f}"


def kpi(label: str, value: str, note: str | None = None, accent: bool = False, badge: str | None = None):
    """Stat tile: label, big value, optional one-line note and an optional dbc.Badge (2-digit value)."""
    return html.Div(
        className="kpi" + (" kpi-accent" if accent else ""),
        children=[
            html.Div(label, className="kpi-label"),
            html.Div([value, dbc.Badge(badge, color="light", text_color="dark", className="ms-2 kpi-badge")
                      if badge else None], className="kpi-value"),
            html.Div(note, className="kpi-note") if note else None,
        ],
    )


def card(title: str | None, children, subtitle: str | None = None, span: int = 1, graph_id: str | None = None):
    """Bootstrap card inside a grid column. `span=2` makes it full width. Graphs get a loading spinner."""
    if graph_id:
        children = [dcc.Graph(id=graph_id, config={"displaylogo": False, "responsive": True})]
    elif not isinstance(children, list):
        children = [children]
    body = [dbc.Spinner(c, color="primary", size="sm", delay_show=250, spinner_class_name="graph-spinner")
            if isinstance(c, dcc.Graph) else c for c in children]
    parts = []
    if title:
        parts.append(dbc.CardHeader(html.H3(title, className="card-title")))
    inner = ([html.P(subtitle, className="card-sub")] if subtitle else []) + body
    parts.append(dbc.CardBody(inner))
    return dbc.Col(dbc.Card(parts, className="h-100"), xs=12, md=12 if span == 2 else 6, className="mb-3")


def grid(children):
    return dbc.Row(children, className="g-3")


def controls(children):
    return dbc.Row(children, className="g-3 mb-3 align-items-end controls")


def control(label: str, component, width: str | None = None, help: str | None = None):
    """A labelled input in its own column. `help` adds a dbc.Tooltip on the label."""
    tip_id = f"tip-{next(_ids)}"
    label_el = html.Label(label + (" ⓘ" if help else ""), id=tip_id, className="control-label")
    kids = [label_el, component]
    if help:
        kids.append(dbc.Tooltip(help, target=tip_id, placement="top"))
    props = {"style": {"flex": f"0 0 {width}", "maxWidth": "100%"}} if width else {"md": True}
    return dbc.Col(kids, xs=12, className="control", **props)


def notice(title: str, body: str, kind: str = "info"):
    return dbc.Alert([html.Strong(title), html.Span(" " + body)], color="warning" if kind == "warn" else "info",
                     className="notice")


def observation(children, id: str | None = None):
    """The written observation that goes with a plot or table."""
    props = {"id": id} if id else {}
    return dbc.Alert([html.Strong("Observation. "), children], color="light", className="observation", **props)


def conclusion_badge(reject: bool):
    return dbc.Badge("Reject H0" if reject else "Fail to reject H0", color="danger" if reject else "secondary",
                     className="fs-6")


def table(headers, rows, align=None, caption: str | None = None):
    """Bootstrap table. `rows` is a list of lists of strings / components. `align` = list of 'l' / 'r'."""
    align = align or ["l"] + ["r"] * (len(headers) - 1)
    head = html.Thead(html.Tr([html.Th(h, className=f"a-{a}") for h, a in zip(headers, align)]))
    body = html.Tbody([html.Tr([html.Td(c, className=f"a-{a}") for c, a in zip(row, align)]) for row in rows])
    children = [head, body]
    if caption:
        children.insert(0, html.Caption(caption))
    return html.Div(className="table-wrap", children=dbc.Table(children, size="sm", hover=True, className="table"))


def select(id: str, options, value, **kw):
    return dbc.Select(id=id, options=options, value=value, **kw)


def radio(id: str, options, value, inline: bool = True):
    return dbc.RadioItems(id=id, className="radio", inline=inline, options=options, value=value)


def switch(id: str, label: str, value: bool = False):
    return dbc.Switch(id=id, label=label, value=value, className="mt-1")


def waiting(msg: str):
    return notice("Waiting for the back end.", msg, kind="warn")
