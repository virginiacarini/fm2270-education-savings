"""Education Savings Portfolio for Parents: the Streamlit app.

2270 Financial Modeling (Nova SBE), group AH.

The app is a thin layer over engine.py, the same file that the notebook writes and runs. Every
number on the page comes from an engine function called exactly as the notebook calls it, so the
app and the notebook agree (see the "Reproducibility check" at the bottom of the page). This file
holds only the inputs, the caching, the formatting and the charts.

Run locally:  pip install -r requirements.txt  then  streamlit run app.py
"""
from __future__ import annotations

import concurrent.futures
import html
import json
import math
import pathlib
import threading
import types

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine

REPO_URL = "https://github.com/virginiacarini/fm2270-education-savings"
APP_URL = "https://fm2270-education-savings.streamlit.app"

HERE = pathlib.Path(__file__).resolve().parent
SNAPSHOT = HERE / "data" / "snapshot_monthly.csv"
REPRO_FILE = HERE / "data" / "reproducibility.json"
LIVE_TIMEOUT = 75  # seconds; after this the app stops waiting for the live download and uses the snapshot

# The default inputs are the notebook's flagship case (Part 8a), so the first view reproduces the prospectus.
DEFAULT_AGES = (6, 4, 2, 0)
DEFAULT_UNI_AGE = 18
DEFAULT_GOAL = 30_000
DEFAULT_CONTRIBUTION = 200
START_YEARS = list(range(pd.Timestamp(engine.START).year, pd.Timestamp(engine.END).year + 1))
PERIOD = {"monthly": "month", "quarterly": "quarter", "annual": "year"}

# Dark theme: black page, violet for the strategy and the optimizer's answer, blue for the funding ratio and bonds,
# pink for cash, greys for the benchmarks. The three asset colours pass the dataviz validator in dark mode
# (lightness band, chroma, colour-blind and normal-vision separation, contrast on the panel colour).
VIOLET, BLUE, PINK = "#8B72FF", "#2FA8D8", "#E0699A"
INK, INK2, MUTED, LINE, GRID, PANEL = "#F3F4F8", "#B4B8CA", "#7D8398", "#2A2E42", "#1A1D2B", "#0D0E17"
GOOD, BAD = "#3DD68C", "#FF6B6B"
COLORS = {"Strategy": VIOLET, "B1": "#D9DCE6", "B2": "#7D8398", "B3": "#A9AEC0"}
DASH = {"Strategy": "solid", "B1": "solid", "B2": "dot", "B3": "dash"}
ASSET_COLORS = {"equity": VIOLET, "bonds": BLUE, "cash": PINK}
PRICE_COLORS = {"equity": VIOLET, "bonds": BLUE, "cash": PINK}
ASSET_LABELS = {"equity": "Equity", "bonds": "Bonds", "cash": "Cash"}

# Round-2 planning tools (engine section 6C): contribution optimizer, cost estimate, years of study, dynamic option.
MODES = {"optimize": "Find my contribution", "check": "Test my contribution"}
GOAL_MODES = {"own": "My amount", "estimate": "Estimate it"}
UNI_LABELS = {"public": "Public", "private": "Private"}
LIVING_LABELS = {"home": "At home", "away": "Away from home"}
YEARS_OPTIONS = (3, 4, 5)
RULE_LABELS = {"annual": "Static", "dynamic": "Dynamic"}
CONFIDENCE = tuple(engine.CONFIDENCE_LEVELS)
DEFAULT_CONFIDENCE = 0.80
NTH = ("First", "Second", "Third", "Fourth", "Fifth", "Sixth")
NUM_WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six"}
SHARE_WORDS = {1: "the whole", 2: "half", 3: "a third", 4: "a quarter", 5: "a fifth", 6: "a sixth"}
ALMALAUREA_SHORT = (f"Graduates of three-year degrees take {engine.AVG_YEARS_TO_DEGREE:.1f} years on average; "
                    "60.1% finish on time (AlmaLaurea 2026).")
ALMALAUREA = (f"Italian three-year degrees: graduates take {engine.AVG_YEARS_TO_DEGREE:.1f} years on average and only "
              "60.1% finish on time (AlmaLaurea 2026 report). Choose 4 or 5 years to plan for a longer degree.")
FONT = "Manrope, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False, "responsive": True}
MINUS = "−"


# ---------------------------------------------------------------------------------------------
# Formatting
def _finite(x) -> bool:
    try:
        return x is not None and bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def esc(s) -> str:
    return html.escape(str(s))


def eur(x, dec: int = 0) -> str:
    if not _finite(x):
        return "n/a"
    x = float(x)
    neg = x < 0 and round(abs(x), dec) > 0
    return (MINUS if neg else "") + f"EUR {abs(x):,.{dec}f}"


def money(x, dec: int = 0) -> str:
    """A table cell in euros (the unit is in the column header)."""
    if not _finite(x):
        return "n/a"
    x = float(x)
    neg = x < 0 and round(abs(x), dec) > 0
    return (MINUS if neg else "") + f"{abs(x):,.{dec}f}"


def pct(x, dec: int = 1) -> str:
    if not _finite(x):
        return "n/a"
    v = 100.0 * float(x)
    neg = v < 0 and round(abs(v), dec) > 0
    return (MINUS if neg else "") + f"{abs(v):.{dec}f}%"


def ratio(x, dec: int = 2) -> str:
    if not _finite(x):
        return "n/a"
    x = float(x)
    neg = x < 0 and round(abs(x), dec) > 0
    return (MINUS if neg else "") + f"{abs(x):.{dec}f}"


def prob(p) -> str:
    """A probability that never rounds to 0% or 100% unless it is exactly that."""
    if not _finite(p):
        return "n/a"
    v = 100.0 * float(p)
    if v >= 100.0:
        return "100%"
    if v <= 0.0:
        return "0%"
    if v > 99.9:
        return ">99.9%"
    if v < 0.1:
        return "<0.1%"
    return f"{v:.1f}%"


def ordinal(n) -> str:
    n = int(round(float(n)))
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def mon(ts) -> str:
    return f"{pd.Timestamp(ts):%b %Y}"


def day(ts) -> str:
    ts = pd.Timestamp(ts)
    return f"{ts.day} {ts:%b %Y}"


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def per(frequency: str) -> str:
    return PERIOD[frequency]


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def and_list(items) -> str:
    items = [str(x) for x in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def up(x) -> float:
    """A contribution rounded up to the whole euro, so that it still reaches the level it was computed for."""
    return float(max(1, math.ceil(round(float(x), 6))))


def kept(key: str, default):
    """The last value of an input that only shows in some cases (the contribution when it is tested, the goal when it
    is the parent's own amount...). Streamlit forgets an input that is not drawn in a run; this copy brings the value
    back when the input is drawn again."""
    return st.session_state.setdefault("_kept", {}).get(key, default)


def keep(key: str, value):
    st.session_state.setdefault("_kept", {})[key] = value
    return value


# ---------------------------------------------------------------------------------------------
# Data and computations (cached; only small summaries are kept in the cache)
def _load_live_or_snapshot() -> engine.MarketData:
    """engine.load_data downloads live data and falls back to the snapshot by itself; the time
    limit only stops a very slow download from keeping the page waiting."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = pool.submit(engine.load_data, engine.START, engine.END, snapshot=str(SNAPSHOT))
    try:
        return future.result(timeout=LIVE_TIMEOUT)
    except concurrent.futures.TimeoutError:
        data = engine.load_snapshot(SNAPSHOT, engine.START, engine.END)
        data.notes.append(f"Live download took longer than {LIVE_TIMEOUT} seconds; using the data snapshot.")
        return data
    finally:
        pool.shutdown(wait=False)


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=1)
def get_data() -> engine.MarketData:
    return _load_live_or_snapshot()


def _performance_rows(bt: engine.Backtest) -> dict:
    """The statistics of engine.summary_table for a history that stops before the plan ends
    (client_outcome needs every instalment, so only performance() is used)."""
    b1 = bt.runs["B1"].twr[0]
    return {name: engine.performance(run.twr[0], bt.rf[1:], bt.infl[1:], bench=None if name in ("B1", "B2") else b1)
            for name, run in bt.runs.items()}


@st.cache_resource(show_spinner=False)
def compute_lock() -> threading.Lock:
    """One Monte Carlo computation at a time across all visitors: each needs about 150 MB while it
    runs, so several at once could exceed the 1 GB of Streamlit Community Cloud. Each takes well
    under a second, so visitors hardly notice the queue."""
    return threading.Lock()


def _child(name: str, age: int, uni_age: int, goal: float, contribution: float, frequency: str, profile: str,
           years: int) -> engine.Child:
    return engine.Child(name=name, age=int(age), uni_age=int(uni_age), goal=float(goal), contribution=float(contribution),
                        frequency=frequency, profile=profile, years=int(years))


@st.cache_data(show_spinner=False, max_entries=64)
def optimizer_levels(_data: engine.MarketData, fingerprint: str, start_year: int, name: str, age: int, uni_age: int,
                     goal: float, frequency: str, profile: str, years: int) -> dict:
    """The contribution optimizer's answers {confidence: contribution per date}. c*, the constant contribution
    from the start of the plan that pays every instalment on one path, does not depend on the contribution the plan
    actually pays (the engine computes it from a plan paying 1 euro), so it is computed once per goal and horizon.
    Plans that lie in the past are re-run from their start, as in the child's tab."""
    child = _child(name, age, uni_age, goal, 1.0, frequency, profile, years)
    plan = engine.child_plan(child, int(start_year))
    as_of = plan.t0 if plan.dates[-1] <= _data.dates[-1] else _data.dates[-1]
    with compute_lock():
        cs = engine.monte_carlo(_data, plan, as_of=as_of)["cstar"]["Strategy"]
    return {q: engine.contribution_for(cs, q) for q in CONFIDENCE}


@st.cache_data(show_spinner=False, max_entries=64)
def child_view(_data: engine.MarketData, fingerprint: str, start_year: int, name: str, age: int, uni_age: int,
               goal: float, contribution: float, frequency: str, profile: str, years: int = engine.YEARS_OF_STUDY,
               rule: str = "annual", lock_fr: float = engine.LOCK_FR) -> dict:
    """Everything one child's tab shows. The 5,000 scenario paths (about 80 MB per child) are
    summarised here and dropped, so the cache only holds small arrays."""
    child = _child(name, age, uni_age, goal, contribution, frequency, profile, years)
    with compute_lock():
        return _child_view(_data, child, int(start_year), rule, float(lock_fr))


def _child_view(data: engine.MarketData, child: engine.Child, start_year: int, rule: str = "annual",
                lock_fr: float = engine.LOCK_FR) -> dict:
    name = child.name
    pr = engine.project_child(data, child, start_year, rule=rule, lock_fr=lock_fr)
    plan, hist = pr["plan"], pr["historical"]
    complete = pr["mc"] is None
    v = {"name": name, "plan": plan, "hist": hist, "complete": complete, "n_hist": int(pr["n_hist"]),
         "end": data.dates[-1], "start_year": int(start_year), "status": None, "log": None, "table": None,
         "rule": rule, "lock_fr": lock_fr, "lock_hist": None}
    if hist is not None:
        v["status"] = engine.status_at(data, plan, hist.runs["Strategy"])
        v["log"] = engine.allocation_log(hist)
        v["table"] = engine.summary_table(hist) if complete else pd.DataFrame(_performance_rows(hist)).T

    # Monte Carlo. A plan that runs past the data continues from the portfolio actually held at
    # the end of the data (engine.project_child). A plan that lies entirely in the past is re-run
    # from its start on the same scenarios, as the notebook does for the flagship children.
    mc = engine.monte_carlo(data, plan, as_of=plan.t0, rule=rule, lock_fr=lock_fr) if complete else pr["mc"]
    run, paths, s = mc["runs"]["Strategy"], mc["paths"], mc["summary"]["Strategy"]
    m = {"as_of": plan.t0 if complete else data.dates[-1], "n_paths": int(run.V.shape[0]), "summary": s,
         "fan": engine.mc_fan(run, paths),
         "p_inst_full": (run.inst_short < 1e-6).mean(axis=0),
         "due_p50": np.median(run.inst_due, axis=0),
         "w1_nominal": np.percentile(run.v_inst[:, 0], (10, 50, 90))}
    # Contribution optimizer: P(every instalment paid | contribution c) = share of paths with c* <= c (exact), always
    # for the main, static glide path (c* is not defined for the dynamic option).
    cs = np.asarray(mc["cstar"]["Strategy"], float)
    levels = {q: engine.contribution_for(cs, q) for q in CONFIDENCE}
    x = np.linspace(0.0, max(1.6 * levels[CONFIDENCE[-1]], 1.25 * plan.contribution), 241)
    m["opt"] = {"levels": levels, "x": x, "p": engine.success_curve(cs, x),
                "p_now": float(engine.success_curve(cs, [plan.contribution])[0])}
    # Funding ratio = portfolio value / required capital (instalments still due, at that date's prices), up to the
    # first instalment: the realised history for a plan in the past, otherwise the scenario percentiles (every path
    # follows the real history up to the end of the data).
    i0 = int(plan.inst_idx[0])
    if complete:
        req = engine.required_capital(plan, hist.hicp_lag)
        V = hist.runs["Strategy"].V[0]
        m["fr"] = {"hist": engine.funding_ratio(V[:i0], req[:i0]), "fan": None,
                   "fr1": float(hist.runs["Strategy"].v_inst[0, 0] / (plan.goal * hist.hicp_lag[i0] / hist.hicp_lag[0]))}
    else:
        m["fr"] = {"hist": None, "fan": engine.fr_fan(run, paths, mc["cost"]), "fr1": None}
    if hist is not None and hist.runs["Strategy"].locked_at is not None:
        k = int(hist.runs["Strategy"].locked_at[0])
        v["lock_hist"] = hist.plan.dates[k] if k >= 0 else None
    if complete:
        v["cstar"] = {"exact": float(pr["cstar_hist"])}
        # Where the realised history falls among the scenarios: the notebook's "mc_flagship" cell, unchanged.
        o = engine.client_outcome(hist, "Strategy")
        i = plan.inst_idx
        defl = paths.hicp_lag[:, :1] / paths.hicp_lag
        w1r = run.v_inst[:, 0] * defl[:, i[0]]
        netr = run.surplus * defl[:, i[-1]] - (run.inst_short * defl[:, i]).sum(1)
        m.update(p_full=s["p_full"], w1_pct=engine.percentile_of(w1r, o["wealth_t1_real"]),
                 net_pct=engine.percentile_of(netr, o["net_real"]), w1_real_hist=o["wealth_t1_real"],
                 net_real_hist=o["net_real"], w1_real_p50=float(np.median(w1r)))
        v["family_input"] = {"plan": plan, "historical": hist, "mc": None}
    else:
        v["cstar"] = {"p50": s["c_p50"], "p80": s["c_p80"]}
        # engine.family_totals only reads these four arrays of the run (5,000 x 3 numbers each).
        slim = types.SimpleNamespace(v_inst=run.v_inst.copy(), inst_due=run.inst_due.copy(),
                                     surplus=run.surplus.copy(), inst_short=run.inst_short.copy())
        v["family_input"] = {"plan": plan, "historical": hist,
                             "mc": {"runs": {"Strategy": slim}, "summary": {"Strategy": s}}}
    v["mc"] = m
    return v


def _first_january_from(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    year = ts.year if ts.month == 1 else ts.year + 1
    return engine.month_end(pd.Timestamp(year=year, month=1, day=1))


@st.cache_data(show_spinner=False, max_entries=32)
def stress_view(_data: engine.MarketData, fingerprint: str, start_year: int, name: str, age: int, uni_age: int,
                goal: float, contribution: float, frequency: str, profile: str, years: int, rule: str,
                lock_fr: float) -> list:
    """Economic states and what-if scenarios for a plan that runs past the data (engine.what_if: the same random
    draws as the base case, so each difference is the effect of the change, not sampling noise). The what-if
    settings follow the notebook: equity falls 30% two years before university, 12 months without contributions
    starting about three years from now, university costs growing 2 pp a year faster than the HICP, one more year."""
    child = _child(name, age, uni_age, goal, contribution, frequency, profile, years)
    plan = engine.child_plan(child, int(start_year))
    end, t1 = _data.dates[-1], plan.t(1)
    after = end + engine.MONTH
    crash = max(engine.month_end(t1 - pd.DateOffset(months=24)), after)
    pause = _first_january_from(end + pd.DateOffset(months=36))
    if pause + pd.DateOffset(months=12) >= t1:
        pause = _first_january_from(after)
    cases = [(s, f"The last {engine.STATE_WINDOW} months before university are drawn only from months of {s}",
              dict(state=s)) for s in engine.STATES]
    cases.append(("Equity falls 30%", f"A fall of 30% in shares in {mon(crash)}, "
                  + ("two years before university" if crash > after else "next month"), dict(crash=(crash, 0.30))))
    if pause + pd.DateOffset(months=12) < t1:
        cases.append(("Contributions paused", f"No contributions for 12 months from {mon(pause)}",
                      dict(pause=(pause, 12))))
    cases.append(("University costs rise faster", "University costs grow 2 pp a year faster than euro-area inflation",
                  dict(premium=0.02)))
    if plan.n_inst < 6:
        cases.append(("One more year of study", f"{plan.n_inst + 1} yearly instalments instead of {plan.n_inst}",
                      dict(add_year=True)))
    rows = []
    with compute_lock():
        for label, detail, kw in cases:
            s = engine.what_if(_data, plan, as_of=end, rule=rule, lock_fr=lock_fr, **kw)["summary"]["Strategy"]
            rows.append({"label": label, "detail": detail, "p_short": s["p_short"], "net_p50": s["net_real_p50"],
                         "c": {q: s[f"c_p{round(100 * q)}"] for q in CONFIDENCE}, "state": kw.get("state")})
    return rows


@st.cache_data(show_spinner=False, max_entries=2)
def states_table(_data: engine.MarketData, fingerprint: str) -> pd.DataFrame:
    return engine.state_table(_data)


@st.cache_data(show_spinner=False, max_entries=2)
def repro_metrics(_data: engine.MarketData, fingerprint: str) -> dict:
    return engine.reproducibility_metrics(_data)


@st.cache_data(show_spinner=False, max_entries=2)
def asset_table(_data: engine.MarketData, fingerprint: str) -> pd.DataFrame:
    return engine.asset_stats(_data)


# ---------------------------------------------------------------------------------------------
# Small HTML building blocks
# st.html removes inline SVG, so the small marks are drawn with CSS (see .esp-mark and .esp-i in CSS).
ICON_INFO = "<span class='esp-i' aria-hidden='true'>i</span>"
MARK_OK = "<span class='esp-mark ok' title='Paid in full' aria-label='paid in full'></span>"
MARK_KO = "<span class='esp-mark ko' title='Not paid in full' aria-label='not paid in full'></span>"
MARK_SIM = "<span class='esp-mark sim' title='Scenario' aria-label='scenario'></span>"
ICON_TICK = MARK_OK
ICON_CROSS = MARK_KO


def show(body: str) -> None:
    st.html(f"<div class='esp'>{body}</div>")


def section(title: str, lead: str = "", tag: str = "") -> None:
    """A title with its lead paragraph. Inside a window that opens and closes, the window's label is the title, so
    the title is then left empty."""
    parts = [f"<h3 class='esp-h'>{esc(title)}</h3>"] if title else []
    if tag:
        parts.append(f"<div class='esp-tag'>{ICON_INFO}<span>{esc(tag)}</span></div>")
    if lead:
        parts.append(f"<p class='esp-lead'>{lead}</p>")
    show("".join(parts))


def kpi(label: str, value: str, sub: str = "", cls: str = "", extra: str = "") -> str:
    return (f"<div class='esp-kpi {cls}'><div class='l'>{esc(label)}</div><div class='v'>{value}</div>{extra}"
            f"<div class='s'>{sub}</div></div>")


def meter(x, cls: str = "", marks=(), hi: float = 1.0) -> str:
    """A thin bar under a number, filled up to x on a scale from 0 to hi, with ticks at the values in marks
    ((value, css class) pairs: the 100% line of the funding ratio, the lock-in threshold)."""
    def at(y):
        return 100.0 * min(max(float(y) / hi, 0.0), 1.0)
    fill = f"<i style='width:{at(x):.2f}%'></i>" if _finite(x) else ""
    ticks = "".join(f"<b class='{k}' style='left:{at(y):.2f}%'></b>" for y, k in marks)
    return f"<div class='esp-meter {cls}'>{fill}{ticks}</div>"


def big_eur(x, unit: str = "") -> str:
    if not _finite(x):
        return "n/a"
    u = f"<span class='u'>{esc(unit)}</span>" if unit else ""
    sign = MINUS if float(x) < 0 and round(abs(float(x))) > 0 else ""
    return f"<span class='cur'>EUR</span>{sign}{abs(float(x)):,.0f}{u}"


def legend(items) -> None:
    """Chart legend in HTML (it wraps cleanly on a phone). items: (label, color, style)."""
    spans = []
    for label, color, style in items:
        if style in ("solid", "dash", "dot"):
            border = {"solid": "solid", "dash": "dashed", "dot": "dotted"}[style]
            sw = f"<i class='ln' style='border-top:2.5px {border} {color}'></i>"
        elif style == "stripes":
            sw = "<i class='ar st'></i>"
        else:
            sw = f"<i class='ar' style='background:{color}'></i>"
        spans.append(f"<span>{sw}{esc(label)}</span>")
    show(f"<div class='esp-legend'>{''.join(spans)}</div>")


def table_html(columns, rows) -> str:
    """rows: dicts with name, color, cells (already formatted) and strong (bool)."""
    head = "".join(f"<th>{c}</th>" for c in columns)
    body = []
    for r in rows:
        sw = f"<i class='sw' style='background:{r['color']}'></i>" if r.get("color") else ""
        cells = "".join(f"<td>{c}</td>" for c in r["cells"])
        body.append(f"<tr class='{'hl' if r.get('strong') else ''}'><td>{sw}{esc(r['name'])}</td>{cells}</tr>")
    hint = "<p class='esp-swipe'>Swipe the table sideways to see every column.</p>" if len(columns) >= 5 else ""
    return (f"<div class='esp-tw'><table class='esp-t'><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody>"
            f"</table></div>{hint}")


def style_figure(fig: go.Figure, height: int = 330, y_title: str = "", y_format: str | None = None,
                 y_range=None) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=8, r=12, t=12, b=8), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, size=12, color=INK2), hovermode="x unified", dragmode=False,
                      hoverlabel=dict(bgcolor="#151724", bordercolor=LINE, font=dict(family=FONT, size=12, color=INK)))
    fig.update_xaxes(showgrid=False, linecolor=LINE, ticks="outside", tickcolor=LINE, ticklen=4,
                     tickfont=dict(color=MUTED), fixedrange=True, hoverformat="%b %Y", automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED), fixedrange=True, automargin=True,
                     title=dict(text=y_title, font=dict(color=MUTED, size=12)), tickformat=y_format, range=y_range)
    return fig


def glow(fig: go.Figure, x, y, color: str = VIOLET, width: float = 2.6, name: str = "", hover: str = "",
         dash: str = "solid") -> None:
    """The strategy's line, drawn over a wide faint copy of itself so it reads as lit on the dark page."""
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=rgba(color, 0.16), width=width + 7),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=color, width=width, dash=dash), name=name,
                             hovertemplate=hover or None))


def plot(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, key=key)


# ---------------------------------------------------------------------------------------------
# Page style
CSS = """
<style>
:root{--esp-v:#8B72FF;--esp-vl:#B4A5FF;--esp-v2:#6A4FF0;--esp-b:#2FA8D8;--esp-ink:#F3F4F8;--esp-ink2:#B4B8CA;
--esp-mut:#7D8398;--esp-line:#23263A;--esp-line2:#181A27;--esp-panel:#0D0E17;--esp-soft:#131522;--esp-track:#1E2133}
/* Streamlit's own chrome is hidden: the toolbar's buttons, main menu, deploy button, the coloured line at the top and
   the footer. The header and the toolbar themselves stay, transparent, because in Streamlit 1.67 the toolbar holds
   the button that opens the sidebar (stExpandSidebarButton): on a phone the sidebar starts closed and that button is
   the only way to reach the inputs. */
[data-testid="stHeader"]{background:transparent}
[data-testid="stExpandSidebarButton"],[data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"]{color:var(--esp-vl)}
[data-testid="stToolbarActions"],[data-testid="stMainMenu"],[data-testid="stAppDeployButton"],
[data-testid="stDecoration"],#MainMenu,footer{display:none !important}
[data-testid="stMainBlockContainer"]{max-width:1180px;padding-top:2.6rem;padding-bottom:3.5rem}
/* On a phone the button that opens the sidebar sits at the top left (down to 41 px): the page starts below it. */
@media (max-width:640px){[data-testid="stMainBlockContainer"]{padding-left:1rem;padding-right:1rem;padding-top:3.4rem}}
[data-testid="stSidebarUserContent"]{padding-top:1.4rem}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p{font-size:.84rem;font-weight:600;color:var(--esp-ink2)}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,[data-testid="stSidebar"] .stRadio p{font-size:.84rem}
.esp-side-t{font-size:1.15rem;font-weight:800;letter-spacing:-.02em;color:var(--esp-ink)}
.esp-side-s{font-size:.84rem;color:var(--esp-mut);margin-top:.15rem !important}
.esp-side-n{font-size:.78rem;color:var(--esp-mut);margin-top:1rem !important;line-height:1.5}
.esp-note{font-size:.8rem;color:var(--esp-ink2);line-height:1.45;margin:-.2rem 0 .3rem !important}
.esp-note b{color:var(--esp-ink);font-weight:700}
/* One panel per child in the sidebar (st.expander inside the container "child_panels"): an accordion with hairlines,
   "+" when closed and "−" when open on the right, in place of Streamlit's chevron. The content keeps the full
   width of the sidebar, so every number input keeps its − and + buttons. */
.st-key-child_panels{border-top:1px solid var(--esp-line)}
.st-key-child_panels details{border:0;border-bottom:1px solid var(--esp-line);border-radius:0;background:transparent}
.st-key-child_panels details>summary,.st-key-child_panels details>summary:hover,.st-key-child_panels details>summary:active{
padding:11px 0;min-height:0;background:transparent;border-radius:0}
.st-key-child_panels summary>span>span{display:none}
.st-key-child_panels summary::after{content:"+";flex:none;width:1em;margin-left:auto;padding-left:12px;text-align:center;
font-size:1.4rem;font-weight:500;line-height:1;color:var(--esp-ink)}
.st-key-child_panels details[open]>summary::after{content:"−"}
.st-key-child_panels details>summary:hover::after{color:var(--esp-v)}
.st-key-child_panels summary p{font-size:.95rem;font-weight:750;line-height:1.35;color:var(--esp-ink)}
.st-key-child_panels summary em{display:block;margin-top:1px;font-style:normal;font-weight:500;font-size:.8rem;color:var(--esp-mut)}
.st-key-child_panels [data-testid="stExpanderDetails"]{padding:2px 0 18px}
/* Loading screen. Streamlit's running figures at the top right are hidden. Instead, while the script reruns after a
   change of the inputs, a dark veil covers the page with a white ring spinner in the middle; when the run ends the
   veil fades and the updated page shows. Pure CSS, keyed on the run state that Streamlit writes on .stApp
   (data-test-script-state "running", or "rerunRequested" just before), so it cannot stay on once a run ends, with or
   without an error. It also needs a page already built: the links at the bottom (.esp-links, written last) or an
   error message. So the first run of a visit, which builds the page under the "Loading market data" message, runs
   without it. It fades in after 180 ms, so very quick reruns do not flash, and it lets clicks through, so the
   sidebar stays usable. */
[data-testid="stStatusWidget"]{display:none !important}
.stApp::before,.stApp::after{content:"";position:fixed;pointer-events:none;opacity:0;visibility:hidden;
transition:opacity .15s ease,visibility 0s linear .15s}
.stApp::before{inset:0;z-index:1000000;background:rgba(20,20,18,.8);-webkit-backdrop-filter:blur(2px);backdrop-filter:blur(2px)}
.stApp::after{top:50%;left:50%;z-index:1000001;width:44px;height:44px;margin:-22px 0 0 -22px;box-sizing:border-box;
border:4px solid #fff;border-right-color:transparent;border-radius:50%;animation:esp-spin .75s linear infinite paused}
.stApp:is([data-test-script-state="running"],[data-test-script-state="rerunRequested"]):has(.esp-links,[data-testid="stException"])::before,
.stApp:is([data-test-script-state="running"],[data-test-script-state="rerunRequested"]):has(.esp-links,[data-testid="stException"])::after{
opacity:1;visibility:visible;transition:opacity .2s ease .18s,visibility 0s linear .18s;animation-play-state:running}
@keyframes esp-spin{to{transform:rotate(360deg)}}
/* Tabs as a row of buttons: outlined, the open one filled in violet (Streamlit 1.67 builds tabs with react-aria:
   role="tablist", data-testid="stTab", a SelectionIndicator for the underline). On a phone the row wraps. */
.stTabs [role="tablist"]{gap:8px;flex-wrap:wrap;padding-bottom:4px}
.stTabs [role="tablist"]::after,.stTabs .react-aria-SelectionIndicator{display:none}
.stTabs [data-testid="stTab"]{height:auto;padding:7px 16px;border:1px solid var(--esp-line);border-radius:10px;background:var(--esp-panel)}
.stTabs [data-testid="stTab"] p{font-size:.95rem;font-weight:650;color:var(--esp-ink2)}
.stTabs [data-testid="stTab"]:hover p{color:var(--esp-ink)}
.stTabs [data-testid="stTab"][aria-selected="true"]{background:var(--esp-v2);border-color:var(--esp-v2)}
.stTabs [data-testid="stTab"][aria-selected="true"] p{color:#fff}
/* The question at the top of the sidebar: its two answers are too long for one row, so they stack. */
.st-key-mode [role="radiogroup"]{flex-direction:column;flex-wrap:nowrap;gap:6px}
.st-key-mode [role="radiogroup"] button{width:100%;border-radius:10px !important;margin:0 !important}
/* Windows that open and close in the main area: dark panels with a hairline; the title and, on a second muted line,
   the number that matters, so a closed window still answers its question. */
[data-testid="stMain"] [data-testid="stExpander"] details{background:var(--esp-panel);border:1px solid var(--esp-line);border-radius:14px}
[data-testid="stMain"] [data-testid="stExpander"] summary{padding-top:12px;padding-bottom:12px}
[data-testid="stMain"] [data-testid="stExpander"] summary:hover{background:transparent}
[data-testid="stMain"] [data-testid="stExpander"] summary p{font-size:1rem;font-weight:750;line-height:1.35;color:var(--esp-ink)}
[data-testid="stMain"] [data-testid="stExpander"] summary em{display:block;margin-top:2px;font-style:normal;font-weight:500;font-size:.82rem;color:var(--esp-mut)}
.esp{color:var(--esp-ink);font-variant-numeric:tabular-nums;line-height:1.5}
.esp p{margin:0}
.esp-eyebrow{font-size:.78rem;font-weight:600;color:var(--esp-mut);letter-spacing:.02em;margin-bottom:.6rem}
.esp-title{font-size:2.2rem;line-height:1.12;font-weight:800;letter-spacing:-.03em;margin:0 0 .6rem;color:var(--esp-ink);padding:0}
.esp-sub{font-size:1.02rem;color:var(--esp-ink2);max-width:44rem}
.esp-hint{font-size:.84rem;color:var(--esp-mut);margin-top:.55rem !important}
.esp-hint .mob{display:none}
@media (max-width:640px){.esp-title{font-size:1.7rem}.esp-hint .desk{display:none}.esp-hint .mob{display:inline}}
.esp-h{font-size:1.18rem;font-weight:750;letter-spacing:-.015em;margin:1.5rem 0 .3rem;color:var(--esp-ink);padding:0;line-height:1.3}
.esp-lead{font-size:.92rem;color:var(--esp-ink2);max-width:52rem}
.esp-tag{display:flex;align-items:center;gap:7px;font-size:.8rem;font-weight:650;color:var(--esp-ink2);margin:.15rem 0 .45rem}
.esp-banner{display:flex;gap:10px;align-items:flex-start;background:var(--esp-soft);border:1px solid var(--esp-line);border-radius:14px;padding:12px 16px;font-size:.9rem;color:var(--esp-ink2)}
.esp-banner .esp-i{margin-top:2px}
.esp-phase .track{position:relative;height:14px}
.esp-phase .bar{position:absolute;left:0;right:0;top:3px;height:8px;border-radius:999px;overflow:hidden;display:flex;background:var(--esp-track)}
.esp-phase .hist{background:var(--esp-v)}
.esp-phase .sim{background:rgba(139,114,255,.3)}
.esp-phase .tick{position:absolute;top:0;width:3px;height:14px;margin-left:-1.5px;background:var(--esp-ink);border-radius:2px}
.esp-phase .lg{display:flex;flex-wrap:wrap;gap:4px 18px;margin-top:8px;font-size:.8rem;color:var(--esp-ink2)}
.esp-phase .lg i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.esp-phase .lg i.tk{width:3px;height:11px;border-radius:2px;background:var(--esp-ink)}
.esp-phase .note{font-size:.9rem;color:var(--esp-ink2);margin-bottom:8px}
.esp-strip{display:flex;flex-wrap:wrap;align-items:center;gap:6px 24px;border:1px solid var(--esp-line);border-radius:12px;padding:9px 16px}
.esp-strip .it{display:flex;align-items:baseline;gap:8px;flex-wrap:wrap}
.esp-strip .k{color:var(--esp-mut);font-size:.78rem;font-weight:600}
.esp-strip .v{font-weight:750;font-size:.95rem}
.esp-strip .asof{margin-left:auto;color:var(--esp-mut);font-size:.78rem}
@media (max-width:640px){.esp-strip .asof{margin-left:0;width:100%}}
.esp-cap{font-size:.78rem;color:var(--esp-mut);margin-top:.4rem !important;max-width:52rem}
/* The contribution optimizer: the one lit panel of each child's tab. */
[class*="st-key-opt_"]{background:radial-gradient(120% 130% at 0% 0%,rgba(139,114,255,.17),rgba(139,114,255,0) 58%),var(--esp-panel);
border:1px solid rgba(139,114,255,.4);border-radius:20px;padding:22px 24px 16px}
@media (max-width:640px){[class*="st-key-opt_"]{padding:18px 16px 12px}}
.esp-opt .lab{font-size:.72rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--esp-vl)}
.esp-opt .big{font-size:3.1rem;font-weight:800;letter-spacing:-.045em;line-height:1.05;margin-top:10px;color:#fff;white-space:nowrap}
.esp-opt .big .cur{font-size:1.2rem;font-weight:700;color:var(--esp-ink2);margin-right:7px;letter-spacing:0}
.esp-opt .big .u{font-size:1.05rem;font-weight:650;color:var(--esp-ink2);margin-left:6px;letter-spacing:0}
.esp-opt .say{font-size:.95rem;color:var(--esp-ink2);margin-top:8px !important;max-width:32rem}
.esp-opt .say b{color:var(--esp-ink);font-weight:700}
@media (max-width:640px){.esp-opt .big{font-size:2.5rem}}
.esp-goal{font-size:.84rem;color:var(--esp-ink2);margin-top:12px !important;line-height:1.5}
.esp-goal .k{color:var(--esp-mut)}
.esp-lv{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin-top:14px}
.esp-lv .c{border:1px solid var(--esp-line);border-radius:12px;padding:8px 11px;min-width:0}
.esp-lv .q{font-size:.76rem;color:var(--esp-mut);font-weight:700}
.esp-lv .a{font-size:1rem;font-weight:800;margin-top:1px;white-space:nowrap}
/* The confidence choice inside the optimizer: four tiles, the chosen one in violet. It is a horizontal st.radio
   (react-aria in Streamlit 1.67: each option is a div holding the label and its caption); the round marker is
   hidden and the label's ::after covers the whole tile, so a click anywhere on it selects it. */
[class*="st-key-opt_"] [data-testid="stRadio"] [data-testid="stWidgetLabel"] p{font-size:.84rem;font-weight:600;color:var(--esp-ink2)}
[class*="st-key-conf_"]{width:100% !important;container-type:inline-size}
[class*="st-key-conf_"] [data-testid="stRadio"]{width:100%}
[class*="st-key-opt_"] [data-testid="stRadioGroup"]{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;width:100%}
/* In a narrow column (a phone, or the left half of a wide panel) four tiles cannot hold "EUR 1,234": two by two. */
@container (max-width:480px){[class*="st-key-opt_"] [data-testid="stRadioGroup"]{grid-template-columns:repeat(2,minmax(0,1fr))}}
[class*="st-key-opt_"] [data-testid="stRadioGroup"]>div{position:relative;margin:0;padding:8px 11px;border:1px solid var(--esp-line);
border-radius:12px;min-width:0;transition:border-color .15s ease,background-color .15s ease}
[class*="st-key-opt_"] [data-testid="stRadioGroup"]>div:hover{border-color:#3A3F5C}
[class*="st-key-opt_"] [data-testid="stRadioGroup"]>div[data-selected="true"]{border-color:var(--esp-v);background:rgba(139,114,255,.14)}
[class*="st-key-opt_"] [data-testid="stRadioOption"]{margin:0;padding:0;min-height:0;cursor:pointer}
[class*="st-key-opt_"] [data-testid="stRadioOption"]::after{content:"";position:absolute;inset:0;border-radius:12px}
[class*="st-key-opt_"] [data-testid="stRadioOption"]>div>div:first-child:not([data-testid]){display:none}
[class*="st-key-opt_"] [data-testid="stRadioOption"] p{font-size:.76rem;font-weight:700;color:var(--esp-mut)}
[class*="st-key-opt_"] [data-testid="stRadioGroup"]>div[data-selected="true"] [data-testid="stRadioOption"] p{color:var(--esp-vl)}
[class*="st-key-opt_"] [data-testid="stRadioCaption"]{margin:1px 0 0;padding:0}
[class*="st-key-opt_"] [data-testid="stRadioCaption"] p{font-size:1rem;font-weight:800;color:var(--esp-ink);white-space:nowrap}
/* Text and curve side by side only when the panel is wide enough for both; otherwise they stack. */
[class*="st-key-opt_"] [data-testid="stHorizontalBlock"]{row-gap:1.1rem}
[class*="st-key-opt_"] [data-testid="stColumn"]{min-width:min(100%,300px)}
.esp-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:12px}
.esp-kpi{background:var(--esp-panel);border:1px solid var(--esp-line);border-radius:16px;padding:16px 18px 18px;min-width:0}
.esp-kpi .l{font-size:.7rem;font-weight:700;letter-spacing:.09em;text-transform:uppercase;color:var(--esp-mut);line-height:1.35}
.esp-kpi .v{font-size:1.9rem;font-weight:800;letter-spacing:-.03em;line-height:1.15;margin-top:8px;white-space:nowrap}
.esp-kpi .v .cur{font-size:1rem;font-weight:700;color:var(--esp-mut);margin-right:5px;letter-spacing:0}
.esp-kpi .v .u{font-size:.95rem;font-weight:650;color:var(--esp-mut);margin-left:5px;letter-spacing:0}
.esp-kpi .s{font-size:.8rem;color:var(--esp-ink2);margin-top:7px;line-height:1.45}
.esp-kpi.msg{background:rgba(139,114,255,.08);border-color:rgba(139,114,255,.42)}
.esp-kpi.msg .v{color:#CFC4FF;font-size:1.28rem;white-space:normal;letter-spacing:-.015em;line-height:1.25}
@media (max-width:640px){.esp-kpi .v{font-size:1.65rem}}
.esp-meter{position:relative;height:6px;border-radius:3px;background:var(--esp-track);margin-top:12px}
.esp-meter i{position:absolute;left:0;top:0;bottom:0;border-radius:3px;background:var(--esp-v)}
.esp-meter.fr i{background:var(--esp-b)}
.esp-meter b{position:absolute;top:-4px;width:2px;height:14px;margin-left:-1px;border-radius:1px;background:var(--esp-ink)}
.esp-meter b.lk{background:var(--esp-vl)}
.esp-pay{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.esp-pay .c{border:1px solid var(--esp-line);border-radius:16px;padding:14px 16px;min-width:0}
.esp-pay .top{display:flex;align-items:center;gap:10px}
.esp-pay .when{font-weight:750}
.esp-pay .nth{color:var(--esp-mut);font-size:.78rem;margin-left:auto}
.esp-pay .amt{font-size:1.35rem;font-weight:800;letter-spacing:-.02em;margin-top:10px}
.esp-pay .amt .cur{font-size:.85rem;font-weight:700;color:var(--esp-mut);margin-right:4px;letter-spacing:0}
.esp-pay .s{font-size:.8rem;color:var(--esp-ink2);margin-top:3px;line-height:1.45}
.esp-mark{flex:none;position:relative;display:inline-block;width:24px;height:24px;border-radius:50%}
.esp-mark.ok{background:rgba(61,214,140,.14)}.esp-mark.ko{background:rgba(255,107,107,.15)}.esp-mark.sim{background:var(--esp-soft)}
.esp-mark.ok::after{content:"";position:absolute;left:8.5px;top:5px;width:5px;height:10px;border:solid #3DD68C;border-width:0 2.2px 2.2px 0;transform:rotate(45deg)}
.esp-mark.ko::before,.esp-mark.ko::after{content:"";position:absolute;left:6px;top:11px;width:12px;height:2.2px;border-radius:2px;background:#FF6B6B;transform:rotate(45deg)}
.esp-mark.ko::after{transform:rotate(-45deg)}
.esp-mark.sim::after{content:"";position:absolute;left:6px;top:6px;width:12px;height:12px;border-radius:50%;border:1.6px dashed #7D8398;box-sizing:border-box}
.esp-i{flex:none;display:inline-flex;align-items:center;justify-content:center;width:16px;height:16px;border-radius:50%;border:1.4px solid #7D8398;color:#7D8398;font-size:10px;font-weight:800;line-height:1;box-sizing:border-box}
.esp-log{max-height:360px;overflow-y:auto;border:1px solid var(--esp-line);border-radius:16px;padding:2px 16px}
.esp-log .r{display:grid;grid-template-columns:72px 1fr;gap:14px;padding:11px 0;border-bottom:1px solid var(--esp-line2);font-size:.88rem}
.esp-log .r:last-child{border-bottom:0}
.esp-log .d{font-weight:750;white-space:nowrap}
.esp-log .g .lb{font-weight:700}
.esp-log .g .lb.lk{color:var(--esp-vl)}
.esp-log .m{color:var(--esp-mut);font-size:.84rem;margin-top:2px}
.esp-log .r.pl .d{color:var(--esp-mut)}
@media (max-width:640px){.esp-log .r{grid-template-columns:1fr;gap:2px}}
.esp-legend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:.8rem;color:var(--esp-ink2);margin-top:.4rem}
.esp-legend span{display:inline-flex;align-items:center;gap:7px}
.esp-legend .ln{display:inline-block;width:20px;height:0}
.esp-legend .ar{display:inline-block;width:11px;height:11px;border-radius:3px}
.esp-legend .ar.st{border:1px solid rgba(139,114,255,.6);background:repeating-linear-gradient(135deg,#8B72FF 0 1.5px,#0D0E17 1.5px 4px)}
.esp-tw{overflow-x:auto;-webkit-overflow-scrolling:touch;margin-top:.3rem}
.esp-t{width:100%;border-collapse:collapse;font-size:.88rem;font-variant-numeric:tabular-nums}
.esp-t th{font-weight:650;font-size:.75rem;line-height:1.25;color:var(--esp-mut);text-align:right;padding:8px 8px;border-bottom:1px solid var(--esp-line);vertical-align:bottom;min-width:62px}
.esp-t td{padding:10px 8px;text-align:right;border-bottom:1px solid var(--esp-line2);white-space:nowrap}
.esp-t td:first-child{white-space:normal;min-width:150px;line-height:1.35}
.esp-swipe{display:none;font-size:.75rem;color:var(--esp-mut);margin-top:.3rem !important}
@media (max-width:640px){.esp-t{font-size:.82rem}.esp-t th{padding:7px 6px;min-width:56px}.esp-t td{padding:9px 6px}
.esp-t td:first-child{min-width:112px}.esp-swipe{display:block}}
.esp-t th:first-child,.esp-t td:first-child{text-align:left;padding-left:0}
.esp-t tr:last-child td{border-bottom:0}
.esp-t tr.hl td{font-weight:750;color:#fff}
.esp-t tr.hl td:first-child{color:var(--esp-vl)}
.esp-t .sw{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:9px;vertical-align:-1px}
.esp-x{font-size:.88rem;color:var(--esp-ink2);margin-top:.7rem !important;max-width:52rem}
.esp-x b{font-weight:700;color:var(--esp-ink)}
.esp-mix .row{display:flex;align-items:flex-start;gap:10px;padding:9px 0;border-bottom:1px solid var(--esp-line2);font-size:.92rem}
.esp-mix .row:last-of-type{border-bottom:0}
.esp-mix .row i{flex:none;display:inline-block;width:11px;height:11px;border-radius:3px;margin-top:5px}
.esp-mix .row .t{color:var(--esp-mut);font-size:.78rem}
.esp-mix .row .p{margin-left:auto;font-weight:750}
.esp-mix .txt{font-size:.86rem;color:var(--esp-ink2);margin-top:.7rem !important}
.esp-mini{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;margin-top:.2rem}
.esp-mini .c{border:1px solid var(--esp-line);border-radius:14px;padding:12px 14px;min-width:0}
.esp-mini .v{font-size:1.3rem;font-weight:800;letter-spacing:-.02em}
.esp-mini .l{font-size:.8rem;color:var(--esp-ink2);margin-top:2px;line-height:1.4}
/* Economic states and what-if: one row per scenario, a thin bar for the risk of missing an instalment. */
.esp-st{border-top:1px solid var(--esp-line)}
.esp-st .r{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(70px,1fr) 64px 96px;gap:4px 16px;align-items:center;padding:10px 0;border-bottom:1px solid var(--esp-line2)}
.esp-st .r.hd{padding:8px 0;font-size:.72rem;font-weight:650;color:var(--esp-mut);line-height:1.3;align-items:end}
.esp-st .r.base .n{color:var(--esp-vl)}
.esp-st .n{font-weight:700;font-size:.9rem}
.esp-st .d{font-size:.78rem;color:var(--esp-mut);line-height:1.35;margin-top:1px}
.esp-st .bar{position:relative;height:6px;border-radius:3px;background:var(--esp-track)}
.esp-st .bar i{position:absolute;left:0;top:0;bottom:0;border-radius:3px;background:var(--esp-v)}
.esp-st .p,.esp-st .c{text-align:right;font-weight:750;font-size:.92rem;white-space:nowrap}
.esp-st .c .dl{display:block;font-size:.74rem;font-weight:600;color:var(--esp-mut)}
.esp-st .hd .p,.esp-st .hd .c{font-weight:650;font-size:.72rem;white-space:normal}
@media (max-width:640px){.esp-st .r{grid-template-columns:minmax(0,1fr) 58px 84px;gap:4px 10px}.esp-st .bar,.esp-st .hb{display:none}}
.esp-fam{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:12px}
.esp-foot{border-top:1px solid var(--esp-line);margin-top:2.2rem;padding-top:.4rem}
.esp-cols{max-width:52rem}
.esp-cols ul{margin:.3rem 0 0;padding-left:1.1rem}
.esp-cols li{font-size:.88rem;color:var(--esp-ink2);margin:.3rem 0;line-height:1.5}
.esp-cols li b{color:var(--esp-ink)}
.esp dl.esp-dl{margin:.3rem 0 0 !important;padding:0 !important}
.esp-dl div{display:grid;grid-template-columns:170px 1fr;gap:12px;padding:8px 0;border-bottom:1px solid var(--esp-line2);font-size:.88rem}
.esp-dl div:last-child{border-bottom:0}
.esp-dl dt{font-weight:700;margin:0}
.esp-dl dd{margin:0;color:var(--esp-ink2)}
@media (max-width:640px){.esp-dl div{grid-template-columns:1fr;gap:2px}}
.esp-links{font-size:.86rem;color:var(--esp-mut);margin-top:1.4rem !important;line-height:1.8}
.esp-links a{color:var(--esp-vl);text-decoration:none;font-weight:650;overflow-wrap:anywhere}
.esp-ok{display:flex;align-items:center;gap:8px;font-weight:700;font-size:.92rem}
.esp-ok.bad{color:#FF8A8A}
.esp-code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.82rem}
</style>
"""


# ---------------------------------------------------------------------------------------------
# Sidebar: the inputs
def child_panel_label(i: int, frequency: str, mode: str) -> str:
    """The header of a child's panel: 'Child 1' and, in italics (set smaller and muted by the CSS), the age and what
    drives the plan: the goal when the app finds the contribution, the contribution when the parent tests one. The
    values are read from the widgets' session state, so the header always matches the inputs inside the panel."""
    ss = st.session_state
    age = int(ss.get(f"age_{i}", DEFAULT_AGES[i]))
    if mode == "check":
        contribution = ss.get(f"contrib_{i}", kept(f"contrib_{i}", DEFAULT_CONTRIBUTION))
        return f"Child {i + 1} *age {age} · {eur(contribution)}/{per(frequency)}*"
    if ss.get(f"goalmode_{i}", "own") == "estimate":
        uni = ss.get(f"unitype_{i}", kept(f"unitype_{i}", "public"))
        living = ss.get(f"living_{i}", kept(f"living_{i}", "home"))
        return f"Child {i + 1} *age {age} · {UNI_LABELS[uni].lower()}, {LIVING_LABELS[living].lower()}*"
    goal = ss.get(f"goal_{i}", kept(f"goal_{i}", DEFAULT_GOAL))
    return f"Child {i + 1} *age {age} · goal {eur(goal)}*"


def sidebar() -> dict:
    with st.sidebar:
        show("<p class='esp-side-t'>Your plan</p><p class='esp-side-s'>Results update as soon as you change a value.</p>")
        mode = st.segmented_control(
            "What do you want to know?", list(MODES), format_func=MODES.get, default="optimize", required=True,
            key="mode", width="stretch",
            help="Find my contribution: you set the goal and how sure you want to be of reaching it, and the app finds "
                 "the amount to save. Test my contribution: you set the amount, and the app shows the chance of "
                 "reaching the goal.")
        start_year = st.selectbox(
            "Start year of saving", START_YEARS, index=START_YEARS.index(engine.FLAGSHIP_START), key="start_year",
            help=f"Saving starts on 1 January of this year. Market data run to {mon(engine.END)}: "
                 "anything later is simulated.")
        frequency = st.selectbox(
            "Contribution frequency", list(engine.FREQUENCIES), index=0, format_func=cap, key="frequency",
            help="Monthly: at every month-end. Quarterly: at the end of March, June, September and December. "
                 "Annual: at the end of December. The first contribution is invested on the day saving starts.")
        profiles = list(engine.PROFILES)
        profile = st.radio(
            "Risk level", profiles, index=profiles.index("Balanced"), key="profile",
            captions=[engine.PROFILES[p]["description"] for p in profiles],
            help="Equity at the start and at the first instalment: " + "; ".join(
                f"{p} {engine.PROFILES[p]['e_max']:.0%} to {engine.PROFILES[p]['e_end']:.0%}" for p in profiles) + ".")
        rule = st.segmented_control(
            "Glide path", list(RULE_LABELS), format_func=RULE_LABELS.get, default="annual", required=True,
            key="rule", width="stretch",
            help="Static: the planned glide path, whatever the markets do. Dynamic: at a January rebalancing, once the "
                 "funding ratio reaches the threshold, the portfolio moves to its final, safest mix and keeps it.")
        lock_fr = engine.LOCK_FR
        if rule == "dynamic":
            lock = st.slider(
                "Lock in at a funding ratio of", min_value=100, max_value=150, step=5,
                value=kept("lock_fr", int(round(100 * engine.LOCK_FR))), format="%d%%", key="lock_fr",
                help="The funding ratio is the portfolio's value divided by the instalments still due, at today's "
                     "prices. At 100% the money saved would already pay every instalment at today's prices.")
            lock_fr = keep("lock_fr", int(lock)) / 100.0
        n = int(st.number_input("Number of children", min_value=1, max_value=4, value=2, step=1, key="n_children"))
        children = []
        panels = st.container(key="child_panels", gap=None)
        for i in range(n):
            name = f"Child {i + 1}"
            # One panel per child, closed at first. The key keeps a panel open while its header changes.
            with panels.expander(child_panel_label(i, frequency, mode), key=f"child_panel_{i}"):
                left, right = st.columns(2)
                age = int(left.number_input("Age in start year", min_value=0, max_value=20, value=DEFAULT_AGES[i],
                                            step=1, key=f"age_{i}", help="The age the child reaches during the start year."))
                uni = int(right.number_input("University age", min_value=17, max_value=20, value=DEFAULT_UNI_AGE, step=1,
                                             key=f"uni_{i}", help="The age at which the first instalment is due "
                                                                  "(end of September of that year)."))
                goal_mode = st.segmented_control(
                    "University goal", list(GOAL_MODES), format_func=GOAL_MODES.get, default="own", required=True,
                    key=f"goalmode_{i}", width="stretch",
                    help="My amount: the total you want to have, in euros of the start year. Estimate it: the app "
                         "estimates the cost of the degree from Italian averages.")
                goal, uni_type, living = None, "public", "home"
                if goal_mode == "estimate":
                    uni_type = keep(f"unitype_{i}", st.segmented_control(
                        "Type of university", list(UNI_LABELS), format_func=UNI_LABELS.get,
                        default=kept(f"unitype_{i}", "public"), required=True, key=f"unitype_{i}", width="stretch",
                        help="Public: state universities. Private: non-state universities, online ones excluded."))
                    living = keep(f"living_{i}", st.segmented_control(
                        "The student lives", list(LIVING_LABELS), format_func=LIVING_LABELS.get,
                        default=kept(f"living_{i}", "home"), required=True, key=f"living_{i}", width="stretch",
                        help="Away from home: rent and the other costs of living in another city."))
                else:
                    goal = float(keep(f"goal_{i}", st.number_input(
                        f"Total goal (EUR, in {start_year} euros)", min_value=1_000, max_value=1_000_000,
                        value=kept(f"goal_{i}", DEFAULT_GOAL), step=1_000, key=f"goal_{i}",
                        help="The full cost of the degree, in euros of the start year. It is paid in equal yearly "
                             "instalments that grow with euro-area inflation.")))
                years = int(st.segmented_control(
                    "Years of study", list(YEARS_OPTIONS), format_func=lambda y: f"{y} years",
                    default=engine.YEARS_OF_STUDY, required=True, key=f"years_{i}", width="stretch",
                    help=ALMALAUREA))
                show(f"<p class='esp-note'>{esc(ALMALAUREA_SHORT)}</p>")
                note = st.empty()  # the estimated goal, written by main() once the market data are loaded
                contribution = None
                if mode == "check":
                    contribution = float(keep(f"contrib_{i}", st.number_input(
                        f"Contribution per {per(frequency)} (EUR)", min_value=10, max_value=100_000,
                        value=kept(f"contrib_{i}", DEFAULT_CONTRIBUTION), step=10, key=f"contrib_{i}",
                        help="A fixed amount, paid from the start until the month before the first instalment.")))
                error = None
                if age > uni:
                    error = (f"{name}: the age in {start_year} ({age}) is above the university age ({uni}). "
                             "Lower the age or raise the university age.")
                    st.error(error)
            children.append({"name": name, "age": age, "uni_age": uni, "goal_mode": goal_mode, "goal": goal,
                             "uni_type": uni_type, "living": living, "years": years, "contribution": contribution,
                             "confidence": None, "note": note, "error": error})
        show(f"<p class='esp-side-n'>Fixed for every plan: trading costs of {engine.TC:.2%} of each amount bought or "
             "sold; full rebalancing every January; one instalment at the end of September of each year of study, "
             "from the year the child reaches the university age.</p>")
    return {"start_year": int(start_year), "frequency": frequency, "profile": profile, "mode": mode, "rule": rule,
            "lock_fr": float(lock_fr), "children": children}

# ---------------------------------------------------------------------------------------------
# Page header and data
def header() -> None:
    show("<div class='esp-eyebrow'>2270 Financial Modeling · Nova SBE · Group AH</div>"
         "<h1 class='esp-title'>Education Savings Portfolio for Parents</h1>"
         "<p class='esp-sub'>For euro-area parents who save a fixed amount for each child's university, in a "
         "portfolio that takes risk off as the first instalment approaches.</p>"
         "<p class='esp-hint'><span class='desk'>Set up your plan in the sidebar on the left.</span>"
         "<span class='mob'>Tap the arrow at the top left to set up your plan.</span> Each child has a separate "
         "portfolio; the Family tab adds them up.</p>")


def load_or_stop() -> engine.MarketData:
    try:
        with st.spinner("Loading market data from Yahoo Finance and the ECB (first visit only, up to a minute)..."):
            return get_data()
    except Exception as exc:
        st.error("The market data could not be loaded, and the saved snapshot could not be read either. "
                 "Please reload the page in a few minutes.")
        with st.expander("Technical details"):
            st.code(f"{type(exc).__name__}: {exc}")
        st.stop()


def data_banner(data: engine.MarketData, expected: dict | None) -> None:
    if data.source != "snapshot":
        return
    same = expected is not None and expected.get("data_fingerprint") == data.fingerprint()
    show(f"<div class='esp-banner'>{ICON_INFO}<div><b>Using the saved data snapshot.</b> The live download from "
         "Yahoo Finance or the ECB did not work just now, so the app uses the copy of the same monthly data saved by "
         f"the notebook ({mon(data.dates[0])} to {mon(data.dates[-1])}). "
         + ("It is identical to the data behind the notebook's results." if same else
            "See the reproducibility check at the bottom of the page.") + "</div></div>")


def read_expected() -> dict | None:
    try:
        return json.loads(REPRO_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------------------------
# One child's tab
def render_phase(v: dict) -> None:
    plan, nh, T = v["plan"], v["n_hist"], v["plan"].T
    ticks = "".join(f"<span class='tick' style='left:{100.0 * k / T:.3f}%' title='Instalment {j}'></span>"
                    for j, k in enumerate(plan.inst_idx, 1))
    if v["complete"]:
        note = ("This whole plan lies in the past, so every number in this tab is what really happened with these "
                "inputs.")
        bar = "<div class='hist' style='width:100%'></div>"
        lg = f"<span><i style='background:{VIOLET}'></i>Real market data · {mon(plan.dates[1])} to {mon(plan.dates[-1])} · {T} months</span>"
    else:
        h = 100.0 * nh / T
        note = (f"Real market data up to {mon(v['end'])}; after that, {v['mc']['n_paths']:,} hypothetical scenarios. "
                "Results that depend on the scenarios are marked as such: they are not forecasts.")
        bar = f"<div class='hist' style='width:{h:.3f}%'></div><div class='sim' style='width:{100 - h:.3f}%'></div>"
        lg = (f"<span><i style='background:{VIOLET}'></i>Real market data · {mon(plan.dates[1])} to {mon(v['end'])} · {nh} months</span>"
              f"<span><i style='background:{rgba(VIOLET, 0.3)}'></i>Hypothetical scenarios · {mon(plan.dates[nh + 1])} to "
              f"{mon(plan.dates[-1])} · {T - nh} months</span>")
    lg += "<span><i class='tk'></i>Instalments</span>"
    show(f"<div class='esp-phase'><p class='note'>{note}</p><div class='track'><div class='bar'>{bar}</div>{ticks}</div>"
         f"<div class='lg'>{lg}</div></div>")


def render_status(v: dict) -> None:
    s = v["status"]
    if not s:
        return
    if s["months_to_first"] > 0:
        k1, v1 = "Time to the first instalment", cap(s["time_left"])
    else:
        k1, v1 = "Plan status", cap(s["time_left"])
    when = "the end of this plan" if v["complete"] and pd.Timestamp(s["as_of"]) < v["end"] else "the last month with data"
    show(f"<div class='esp-strip'><div class='it'><span class='k'>{k1}</span><span class='v'>{esc(v1)}</span></div>"
         f"<div class='it'><span class='k'>Amount still missing</span><span class='v'>{eur(s['still_to_go'])} still to go"
         f"</span></div><div class='asof'>Measured at {day(s['as_of'])}, {when}</div></div>"
         "<p class='esp-cap'>“Still to go” is the instalments not yet paid, at the prices of that date, minus what the "
         "portfolio is worth on that date. It ignores future returns and future contributions.</p>")


def render_kpis(v: dict, c: dict, inputs: dict) -> None:
    plan, m, freq = v["plan"], v["mc"], inputs["frequency"]
    sy, t1, n = v["start_year"], plan.t(1), plan.n_inst
    start = f"Jan {sy}"
    every = f"all {NUM_WORDS[n].lower()}"
    marks = [(1.0, "")] + ([(v["lock_fr"], "lk")] if v["rule"] == "dynamic" else [])
    lock_txt = (f" The violet tick is the lock-in threshold, {pct(v['lock_fr'], 0)}." if v["rule"] == "dynamic" else "")
    cards = []
    if v["complete"]:
        s = v["table"].loc["Strategy"]
        n_full = int(s["n_full"])
        cards.append(kpi("Wealth at the first instalment", big_eur(s["wealth_t1"]),
                         f"{mon(t1)}, just before the first payment · {eur(s['wealth_t1_real'])} in {sy} euros"))
        paid_dates = and_list(mon(plan.t(j)) for j in range(1, n + 1))
        cards.append(kpi("Instalments paid in full", f"{n_full}<span class='u'>of {n}</span>",
                         paid_dates if n_full == n else f"{n - n_full} of the {NUM_WORDS[n].lower()} not paid in full"))
        fr1 = m["fr"]["fr1"]
        cards.append(kpi("Funding ratio at the first instalment", pct(fr1, 0),
                         f"Wealth just before the first payment against {every} instalments at the prices of "
                         f"{mon(t1)}: from 100% up, everything was already saved." + lock_txt,
                         extra=meter(fr1, "fr", marks, hi=1.5)))
        cstar = v["cstar"]["exact"]
        if n_full == n:
            title = "Goal reached"
            text = (f"All {NUM_WORDS[n].lower()} instalments were paid in full, with {eur(s['surplus'])} left over "
                    "after the last one.")
        else:
            title = "Goal not reached"
            text = (f"{n_full} of {n} instalments were paid in full; {eur(s['shortfall'])} was missing in total. "
                    f"{eur(cstar)} a {per(freq)} from {start} would have paid them all.")
        cards.append(kpi("Is the goal reached?", esc(title), esc(text), cls="msg"))
    else:
        ms, end = m["summary"], v["end"]
        if t1 <= end:
            cards.append(kpi("Wealth at the first instalment", big_eur(m["w1_nominal"][1]),
                             f"{mon(t1)}, actual value · {eur(ms['w1_real_p50'])} in {sy} euros"))
        else:
            cards.append(kpi("Estimated wealth at the first instalment", big_eur(ms["w1_real_p50"]),
                             f"Median scenario for {mon(t1)}, in {sy} euros like the goal · 10% to 90% of scenarios: "
                             f"{eur(ms['w1_real_p10'])} to {eur(ms['w1_real_p90'])}"))
        past = [j for j in range(1, n + 1) if plan.t(j) <= end]
        short_past = [j for j in past if v["hist"] is not None
                      and v["hist"].runs["Strategy"].inst_short[0, j - 1] >= 1e-6]
        sub = f"Share of the {m['n_paths']:,} hypothetical scenarios that pay {every} instalments in full"
        if past:
            sub = (f"{len(past) - len(short_past)} of {len(past)} instalment{'s' if len(past) > 1 else ''} already "
                   f"paid in full. " + sub)
        cards.append(kpi(f"Chance of paying {every}", prob(ms["p_full"]), sub, extra=meter(ms["p_full"])))
        status = v["status"]
        fr_now = status["funding_ratio"] if status else None
        if _finite(fr_now):
            sub = (f"Wealth at {mon(status['as_of'])} against the {status['remaining_instalments']} instalments still "
                   "due, at today's prices.")
            if t1 > end:
                sub += (f" Median at the first instalment: {pct(ms['fr1_p50'], 0)} (10% to 90% of scenarios: "
                        f"{pct(ms['fr1_p10'], 0)} to {pct(ms['fr1_p90'], 0)}).")
            cards.append(kpi("Funding ratio today", pct(fr_now, 0), sub + lock_txt,
                             extra=meter(fr_now, "fr", marks, hi=1.5)))
        else:
            cards.append(kpi("Funding ratio at the first instalment", pct(ms["fr1_p50"], 0),
                             f"Median scenario: wealth just before the first payment against {every} instalments at "
                             f"the prices of {mon(t1)}." + lock_txt, extra=meter(ms["fr1_p50"], "fr", marks, hi=1.5)))
        c80 = v["cstar"]["p80"]
        p = ms["p_full"]
        instead = f"Paying {eur(c80)} a {per(freq)} from {start} instead would have done so in 80% of them."
        if short_past:
            title = "Goal not reached"
            text = (f"The {mon(plan.t(short_past[0]))} instalment could not be paid in full. "
                    f"Paying {eur(c80)} a {per(freq)} from {start} would have paid {every} in 80% of the scenarios.")
        elif p >= 0.8:
            title = "Likely to reach the goal"
            text = f"{prob(p)} of the hypothetical scenarios pay {every} instalments in full."
        elif p >= 0.5:
            title = "The goal is uncertain"
            text = f"Only {prob(p)} of the scenarios pay {every} instalments in full. {instead}"
        elif p > 0:
            title = "The goal is at risk"
            text = f"Only {prob(p)} of the scenarios pay {every} instalments in full. {instead}"
        else:
            title = "The goal is out of reach"
            text = f"None of the scenarios pays {every} instalments in full. {instead}"
        cards.append(kpi("Will the goal be reached?", esc(title), esc(text) + " Scenarios, not forecasts.", cls="msg"))
    show(f"<div class='esp-kpis'>{''.join(cards)}</div>")


def render_payouts(v: dict, c: dict) -> None:
    plan, m, sy, n = v["plan"], v["mc"], v["start_year"], v["plan"].n_inst
    ages = and_list(c["uni_age"] + j for j in range(n))
    section("Payout schedule",
            f"{NUM_WORDS[n]} instalments at the end of September of the years the child turns {ages}. Each is "
            f"{SHARE_WORDS[n]} of the goal, raised with euro-area inflation (the latest published month of the HICP).")
    cards = []
    for j in range(1, n + 1):
        t = plan.t(j)
        nth = NTH[j - 1] + " instalment"
        if t <= v["end"]:
            run = v["hist"].runs["Strategy"]
            due, paid, short = run.inst_due[0, j - 1], run.inst_paid[0, j - 1], run.inst_short[0, j - 1]
            ok = short < 1e-6
            mark = MARK_OK if ok else MARK_KO
            sub = "Paid in full" if ok else f"Paid {eur(paid)}; {eur(short)} short"
            amount = big_eur(due)
        else:
            mark = MARK_SIM
            amount = big_eur(plan.goal / n)
            sub = (f"In {sy} euros; about {eur(m['due_p50'][j - 1])} in the money of that day (median scenario). "
                   f"Paid in full in {prob(m['p_inst_full'][j - 1])} of the scenarios.")
        cards.append(f"<div class='c'><div class='top'>{mark}<span class='when'>{mon(t)}</span>"
                     f"<span class='nth'>{nth}</span></div><div class='amt'>{amount}</div><div class='s'>{sub}</div></div>")
    show(f"<div class='esp-pay'>{''.join(cards)}</div>")


def _split_message(msg: str):
    """Engine messages read 'Jan 2018: <glide-path part>. Market drift had ...'."""
    date, rest = msg.split(": ", 1)
    glide, _, drift = rest.partition(" Market drift")
    return date, glide, ("Market drift" + drift) if drift else ""


def render_log(v: dict) -> None:
    section("",
            "Every January the portfolio is rebalanced to its target. Each entry separates the planned change of the "
            "target (the glide path) from the effect of market movements since the last rebalancing (drift).")
    rows = []
    log = v["log"]
    if log is not None:
        for msg in log["message"]:
            date, glide, drift = _split_message(msg)
            rows.append(f"<div class='r'><div class='d'>{esc(date)}</div><div><div class='g'><span class='lb'>Glide path:"
                        f"</span> {esc(glide)}</div><div class='m'>{esc(drift)}</div></div></div>")
    if not v["complete"]:
        plan = v["plan"]
        planned, flat = [], []
        for k in range(v["n_hist"] + 1, plan.T + 1):
            if not plan.rebal[k]:
                continue
            w_old, w_new = plan.targets[k - 1], plan.targets[k]
            if np.allclose(w_old, w_new):
                flat.append(k)
                continue
            # The engine's own wording, without the drift part (future drift depends on markets).
            date, glide, _ = _split_message(engine.change_message(plan.dates[k], plan.tau_m[k], w_old, w_old, w_new))
            planned.append(f"<div class='r pl'><div class='d'>{esc(date)}</div><div><div class='g'><span class='lb'>"
                           f"Planned:</span> {esc(glide)}</div><div class='m'>Market drift will depend on what "
                           "markets do.</div></div></div>")
        first_change = next((k for k in range(v["n_hist"] + 1, plan.T + 1)
                             if plan.rebal[k] and not np.allclose(plan.targets[k - 1], plan.targets[k])), None)
        steady = [k for k in flat if first_change is None or k < first_change]
        if steady:
            w = plan.targets[steady[0]]
            rows.append(f"<div class='r pl'><div class='d'>{mon(plan.dates[steady[0]])}</div><div><div class='g'>"
                        f"<span class='lb'>Planned:</span> the equity target stays at {100 * w[0]:.1f}% every January "
                        f"until {mon(plan.dates[steady[-1]])}, while university is more than 10 years away.</div></div></div>")
        rows.extend(planned)
    if not rows:
        show("<p class='esp-lead'>No January rebalancing has taken place yet.</p>")
        return
    show(f"<div class='esp-log'>{''.join(rows)}</div>")


def fig_growth(v: dict) -> go.Figure:
    hist = v["hist"]
    d = hist.plan.dates
    fig = go.Figure()
    for key in ("B2", "B3", "B1", "Strategy"):
        r = hist.runs[key].twr[0]
        ok = ~np.isnan(r)
        idx = np.r_[1.0, np.cumprod(1.0 + r[ok])]
        x = d[np.r_[True, ok]]
        if key == "Strategy":
            glow(fig, x, idx, COLORS[key], name=engine.PORTFOLIOS[key], hover="%{y:.3f}")
        else:
            fig.add_trace(go.Scatter(x=x, y=idx, mode="lines", name=engine.PORTFOLIOS[key],
                                     line=dict(color=COLORS[key], width=1.6, dash=DASH[key]), hovertemplate="%{y:.3f}"))
    for j in range(1, v["plan"].n_inst + 1):
        if v["plan"].t(j) <= d[-1]:
            fig.add_vline(x=v["plan"].t(j), line=dict(color="#3A3F5C", width=1, dash="dot"))
    return style_figure(fig, y_title="Value of 1 euro", y_format=".2f")


def render_growth(v: dict) -> None:
    hist = v["hist"]
    if hist is None:
        return
    so_far = "" if v["complete"] else f" So far: {mon(hist.plan.dates[1])} to {mon(v['end'])}."
    section("",
            "What 1 euro grew to, after costs, leaving out the effect of contributions and instalments (time-weighted "
            "returns). All four portfolios receive the same contributions and pay the same instalments." + so_far)
    legend([(engine.PORTFOLIOS["Strategy"], COLORS["Strategy"], "solid"), (engine.PORTFOLIOS["B1"], COLORS["B1"], "solid"),
            (engine.PORTFOLIOS["B2"], COLORS["B2"], "dot"), (engine.PORTFOLIOS["B3"], COLORS["B3"], "dash")])
    plot(fig_growth(v), key=f"growth_{v['name']}")
    if v["plan"].t(1) <= hist.plan.dates[-1]:
        show("<p class='esp-cap'>Dotted vertical lines mark the instalments.</p>")
    if not v["complete"] and v["n_hist"] < 24:
        show(f"<p class='esp-cap'>Only {v['n_hist']} months of real data so far: too short to judge the strategy.</p>")


def fig_weights(v: dict) -> go.Figure:
    plan, hist, nh = v["plan"], v["hist"], v["n_hist"]
    fig = go.Figure()
    if hist is not None:
        run, d = hist.runs["Strategy"], hist.plan.dates
        w = run.w_pre[0].copy()
        w[0] = run.w_end[0, 0]
        live = np.r_[True, run.V[0, :-1] > 0]
        for i, a in enumerate(engine.ASSETS):
            fig.add_trace(go.Scatter(x=d[live], y=w[live, i], mode="lines", stackgroup="actual",
                                     name=f"{ASSET_LABELS[a]}, actual", line=dict(width=0.6, color=ASSET_COLORS[a]),
                                     fillcolor=ASSET_COLORS[a], hovertemplate="%{y:.1%}"))
    if not v["complete"]:
        fut = slice(nh, plan.T + 1)
        for i, a in enumerate(engine.ASSETS):
            fig.add_trace(go.Scatter(x=plan.dates[fut], y=plan.targets[fut, i], mode="lines", stackgroup="planned",
                                     name=f"{ASSET_LABELS[a]}, planned", line=dict(width=0, shape="hv"),
                                     fillcolor=rgba(ASSET_COLORS[a], 0.25),
                                     fillpattern=dict(shape="/", fgcolor=ASSET_COLORS[a], bgcolor=rgba(ASSET_COLORS[a], 0.22),
                                                      size=8, solidity=0.3),
                                     hovertemplate="%{y:.1%}"))
    tg = plan.targets
    fig.add_trace(go.Scatter(x=plan.dates, y=tg[:, 0], mode="lines", name="Target: equity",
                             line=dict(color=INK, width=1.4, dash="dash", shape="hv"), hovertemplate="%{y:.1%}"))
    fig.add_trace(go.Scatter(x=plan.dates, y=tg[:, 0] + tg[:, 1], mode="lines", name="Target: equity + bonds",
                             line=dict(color=INK, width=1.2, dash="dot", shape="hv"), hovertemplate="%{y:.1%}"))
    if not v["complete"]:
        fig.add_vline(x=v["end"], line=dict(color=INK, width=1))
    return style_figure(fig, y_format=".0%", y_range=[0, 1])


def fig_pie(w) -> go.Figure:
    fig = go.Figure(go.Pie(labels=[ASSET_LABELS[a] for a in engine.ASSETS], values=[100 * x for x in w], hole=0.64,
                           sort=False, direction="clockwise", textinfo="none",
                           marker=dict(colors=[ASSET_COLORS[a] for a in engine.ASSETS], line=dict(color="#000000", width=2)),
                           hovertemplate="%{label}: %{value:.1f}%<extra></extra>"))
    fig.add_annotation(text=f"<b>{100 * w[0]:.0f}%</b><br><span style='font-size:12px;color:{MUTED}'>equity</span>",
                       showarrow=False, font=dict(family=FONT, size=24, color=INK), x=0.5, y=0.5)
    fig.update_layout(height=230, margin=dict(l=8, r=8, t=8, b=8), showlegend=False, paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT),
                      hoverlabel=dict(bgcolor="#151724", bordercolor=LINE, font=dict(family=FONT, color=INK)))
    return fig


def render_mix(v: dict, inputs: dict) -> None:
    plan, s = v["plan"], v["status"]
    as_of = pd.Timestamp(s["as_of"]) if s else plan.dates[v["n_hist"]]
    k = int(plan.dates.get_loc(as_of))
    w = plan.targets[k]
    prof = engine.PROFILES[inputs["profile"]]
    if v["complete"]:
        when = f"Target mix at {mon(as_of)}, the end of the plan: the mix held while the instalments were paid"
    elif plan.tau_m[k] <= 0:
        when = f"Target mix at {mon(as_of)}: the final mix, held while the instalments are paid"
    else:
        when = f"Target mix at {mon(as_of)}, with {engine.horizon_text(plan.tau_m[k])}"
    section("", esc(when) + ".")
    col1, col2 = st.columns([1, 1.35], vertical_alignment="center")
    with col1:
        plot(fig_pie(w), key=f"pie_{v['name']}")
    with col2:
        rows = "".join(f"<div class='row'><i style='background:{ASSET_COLORS[a]}'></i><div><div>{ASSET_LABELS[a]}</div>"
                       f"<div class='t'>{esc(engine.TICKERS[a])} · {esc(engine.ETF_NAMES[a])}</div></div>"
                       f"<span class='p'>{100 * w[i]:.1f}%</span></div>" for i, a in enumerate(engine.ASSETS))
        show(f"<div class='esp-mix'>{rows}<p class='txt'>{inputs['profile']}: equity stays at {prof['e_max']:.0%} until 10 "
             f"years before the first instalment, then falls in a straight line to {prof['e_end']:.0%}. In the last "
             "3 years the rest moves from bonds into cash. The mix changes with the risk level, the age and the "
             "university age.</p></div>")
    lead = ("Target weights (the glide path, dashed and dotted lines) and the weights actually held (shaded). Between "
            "Januaries market movements make the actual weights drift away from the target; each January they are reset.")
    if not v["complete"]:
        lead += f" After {mon(v['end'])} the striped areas show the planned targets."
    show(f"<p class='esp-lead' style='margin-top:.6rem'>{lead}</p>")
    items = [(f"{ASSET_LABELS[a]}", ASSET_COLORS[a], "area") for a in engine.ASSETS]
    if not v["complete"]:
        items.append(("Planned", VIOLET, "stripes"))
    items += [("Target: equity", INK, "dash"), ("Target: equity + bonds", INK, "dot")]
    legend(items)
    plot(fig_weights(v), key=f"weights_{v['name']}")


def fig_fan(v: dict) -> go.Figure:
    plan, m = v["plan"], v["mc"]
    d, fan = plan.dates, m["fan"]
    k0 = 0 if v["complete"] else v["n_hist"]
    x = d[k0:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=fan[2, k0:], mode="lines", line=dict(width=0, color=VIOLET), name="90th percentile",
                             hovertemplate="EUR %{y:,.0f}"))
    fig.add_trace(go.Scatter(x=x, y=fan[0, k0:], mode="lines", line=dict(width=0, color=VIOLET), fill="tonexty",
                             fillcolor=rgba(VIOLET, 0.16), name="10th percentile", hovertemplate="EUR %{y:,.0f}"))
    glow(fig, x, fan[1, k0:], VIOLET, width=2.4, name="Median scenario", hover="EUR %{y:,.0f}")
    if v["complete"]:
        hist = v["hist"]
        actual = hist.runs["Strategy"].V[0] * hist.hicp_lag[0] / hist.hicp_lag
        fig.add_trace(go.Scatter(x=hist.plan.dates, y=actual, mode="lines", line=dict(color=INK, width=2),
                                 name="What really happened", hovertemplate="EUR %{y:,.0f}"))
    else:
        fig.add_trace(go.Scatter(x=d[:k0 + 1], y=fan[1, :k0 + 1], mode="lines", line=dict(color=INK, width=2),
                                 name="Real data", hovertemplate="EUR %{y:,.0f}"))
        fig.add_vline(x=v["end"], line=dict(color=INK, width=1))
    fig.add_hline(y=plan.goal, line=dict(color=MUTED, width=1, dash="dot"))
    return style_figure(fig, height=340, y_title=f"EUR, in {v['start_year']} euros", y_format=",.0f")


def render_mc(v: dict, data: engine.MarketData) -> None:
    m, plan, sy = v["mc"], v["plan"], v["start_year"]
    ms, n = m["summary"], m["n_paths"]
    method = (f"{n:,} hypothetical market paths built from the {mon(engine.START)} to {mon(engine.END)} monthly returns, "
              f"reshuffled in blocks that last {engine.MC_MEAN_BLOCK} months on average (a stationary block bootstrap, "
              f"fixed seed {engine.MC_SEED}). Each path keeps the months of equity, bonds, cash, inflation and interest "
              "rates together.")
    if v["complete"]:
        section("",
                f"The same plan re-run from {mon(plan.dates[1])} on {method} The white line is what really happened.",
                tag="Hypothetical scenarios, not forecasts")
        legend([("What really happened", INK, "solid"), ("Median scenario", VIOLET, "solid"),
                ("10% to 90% of scenarios", rgba(VIOLET, 0.25), "area"), (f"Goal, in {sy} euros", MUTED, "dot")])
    else:
        section("",
                f"From {mon(plan.dates[v['n_hist'] + 1])} the plan continues on {method} Up to {mon(v['end'])} every "
                "path follows real history.", tag="Hypothetical scenarios, not forecasts")
        legend([("Real data", INK, "solid"), ("Median scenario", VIOLET, "solid"),
                ("10% to 90% of scenarios", rgba(VIOLET, 0.25), "area"), (f"Goal, in {sy} euros", MUTED, "dot")])
    plot(fig_fan(v), key=f"fan_{v['name']}")
    show(f"<p class='esp-cap'>Wealth in {sy} euros, the same units as the goal: each amount is deflated with "
         "euro-area inflation along its own path.</p>")
    cells = [f"<div class='c'><div class='v'>{prob(ms['p_full'])}</div><div class='l'>of the scenarios pay all "
             f"{NUM_WORDS[plan.n_inst].lower()} instalments in full</div></div>"]
    if v["complete"]:
        cells.append(f"<div class='c'><div class='v'>{ordinal(m['w1_pct'])} percentile</div><div class='l'>where the real "
                     f"wealth at the first instalment falls: {prob(m['w1_pct'] / 100)} of the scenarios ended at or below "
                     "it</div></div>")
        cells.append(f"<div class='c'><div class='v'>{ordinal(m['net_pct'])} percentile</div><div class='l'>where the real "
                     "end result (left over or short after the last instalment) falls among the scenarios</div></div>")
    else:
        short = (f"; when they fall short, by {eur(ms['exp_short_real'])} on average, in {sy} euros"
                 if ms["p_short"] > 0 else "")
        cells.append(f"<div class='c'><div class='v'>{prob(ms['p_short'])}</div><div class='l'>of the scenarios fall short "
                     f"of the goal{short}</div></div>")
    show(f"<div class='esp-mini'>{''.join(cells)}</div>")
    cols = [f"EUR, in {sy} euros", "10th percentile", "Median", "90th percentile"] + (
        ["What really happened"] if v["complete"] else [])
    w1 = [money(ms["w1_real_p10"]), money(ms["w1_real_p50"]), money(ms["w1_real_p90"])]
    net = [money(ms["net_real_p10"]), money(ms["net_real_p50"]), money(ms["net_real_p90"])]
    if v["complete"]:
        w1.append(money(m["w1_real_hist"]))
        net.append(money(m["net_real_hist"]))
    rows = [{"name": "Wealth at the first instalment", "cells": w1},
            {"name": "Left over (+) or short (−) at the end", "cells": net}]
    stock = asset_table(data, data.fingerprint())
    iwda = stock.loc[engine.TICKERS["equity"]]
    show(table_html(cols, rows) +
         "<p class='esp-x'>In 10% of the scenarios the result is below the 10th percentile, and in 10% above the 90th. "
         f"The scenarios replay {mon(engine.START)} to {mon(engine.END)}, a strong period for shares (IWDA returned "
         f"{pct(iwda['cagr'])} a year in euros), so they may be optimistic. They show a range of outcomes under these "
         "assumptions; they are not a prediction and not a guarantee.</p>")


def render_tables(v: dict) -> None:
    t, plan = v["table"], v["plan"]
    if t is None:
        return
    rows = {k: t.loc[k] for k in ("Strategy", "B1", "B2", "B3")}
    s, b1, b2, b3 = (rows[k] for k in ("Strategy", "B1", "B2", "B3"))
    hist = v["hist"]
    months = int(s["months"])
    if v["complete"]:
        window = (f"From {mon(plan.dates[1])} to {mon(plan.dates[-1])}, the whole plan ({months} months): first "
                  "contribution to last instalment.")
    else:
        window = (f"Real data so far: {mon(hist.plan.dates[1])} to {mon(v['end'])} ({months} months), the part of the "
                  "plan that has already happened.")
        if months < 36:
            window += " With so few months these statistics say little."
    section("", esc(window))

    def row(k, cells):
        return {"name": engine.PORTFOLIOS[k], "color": COLORS[k], "cells": cells, "strong": k == "Strategy"}

    # Return
    if v["complete"]:
        cols = ["Portfolio", "Average return", "Compound return", "After inflation", "Wealth at 1st instalment (EUR)",
                "Left over at the end (EUR)"]
        body = [row(k, [pct(r["ann_mean"]), pct(r["cagr"]), pct(r["cagr_real"]), money(r["wealth_t1"]), money(r["net"])])
                for k, r in rows.items()]
        tail = ("Wealth at the first instalment is what the account held just before the first payment; left over is "
                "what remained after the last (a minus sign means the instalments could not all be paid).")
    else:
        run_v = {k: hist.runs[k].V[0, -1] for k in rows}
        cols = ["Portfolio", "Average return", "Compound return", "After inflation", f"Wealth at {mon(v['end'])} (EUR)"]
        body = [row(k, [pct(r["ann_mean"]), pct(r["cagr"]), pct(r["cagr_real"]), money(run_v[k])]) for k, r in rows.items()]
        tail = f"Wealth is the value of each portfolio at {day(v['end'])}."
    show(f"<div style='font-weight:750;font-size:.98rem;margin-top:.4rem'>Return</div>" + table_html(cols, body) +
         f"<p class='esp-x'>The strategy grew by <b>{pct(s['cagr'])} a year</b> after costs, or {pct(s['cagr_real'])} a "
         f"year after inflation. Over the same months the 60/40 benchmark (B1) grew by {pct(b1['cagr'])}, the savings "
         f"account (B2) by {pct(b2['cagr'])} and the starting mix held constant (B3) by {pct(b3['cagr'])}. Average "
         "return is 12 times the average monthly return; compound return is the steady yearly rate that leads to the "
         f"same end value; after inflation means in constant prices. {tail}</p>")
    # Risk
    cols = ["Portfolio", "Volatility", "Maximum drawdown"]
    body = [row(k, [pct(r["vol"]), pct(r["max_dd"])]) for k, r in rows.items()]
    show(f"<div style='font-weight:750;font-size:.98rem;margin-top:1.4rem'>Risk</div>" + table_html(cols, body) +
         f"<p class='esp-x'>Volatility measures how much returns swing: with {pct(s['vol'])}, in about two years out of "
         f"three the strategy's return lands within {pct(s['vol'])} of its average (B1: {pct(b1['vol'])}). The maximum "
         f"drawdown is the largest fall from a peak to a later low: <b>{pct(s['max_dd'])}</b> for the strategy against "
         f"{pct(b1['max_dd'])} for B1. The strategy's risk falls as university approaches, so these whole-period "
         "numbers mix a riskier early phase with a calmer final one.</p>")
    # Versus the benchmark
    dash = f"<span style='color:{MUTED}'>—</span>"
    cols = ["Portfolio", "Sharpe ratio", "Alpha a year (vs B1)", "Information ratio (vs B1)", "Beta (vs B1)"]
    body = [row("Strategy", [ratio(s["sharpe"]), pct(s["alpha"]), ratio(s["ir"]), ratio(s["beta"])]),
            row("B1", [ratio(b1["sharpe"]), dash, dash, dash]),
            row("B2", ["n/a", "n/a", "n/a", "n/a"]),
            row("B3", [ratio(b3["sharpe"]), pct(b3["alpha"]), ratio(b3["ir"]), ratio(b3["beta"])])]
    signif = "is" if abs(s["alpha_t"]) >= 1.96 else "is not"
    ir_txt = ("it earned less than the 60/40, as expected for a portfolio that holds more bonds and cash as university "
              "approaches" if s["ir"] < 0 else "it earned more than the 60/40 for the differences it took")
    show(f"<div style='font-weight:750;font-size:.98rem;margin-top:1.4rem'>Compared with the benchmark</div>" +
         table_html(cols, body) +
         f"<p class='esp-x'><b>Sharpe ratio</b> {ratio(s['sharpe'])}: the return above the risk-free rate for each unit of "
         f"volatility; higher is better (B1: {ratio(b1['sharpe'])}). <b>Beta</b> {ratio(s['beta'])}: when the 60/40 moved "
         f"by 1%, the strategy moved by about {ratio(s['beta'])}% on average. <b>Alpha</b> {pct(s['alpha'])} a year: the "
         f"return not explained by moving with the 60/40; with a t-statistic of {ratio(s['alpha_t'])} it {signif} "
         f"statistically different from zero. <b>Information ratio</b> {ratio(s['ir'])}: the extra return over the 60/40 "
         f"per unit of difference between the two; here {ir_txt}. B1 is the benchmark itself; for the savings account "
         "(B2) these ratios are not meaningful because its value hardly moves.</p>")


def render_optimizer(v: dict, c: dict, inputs: dict, i: int) -> None:
    """The contribution optimizer: from the goal and a confidence level to the contribution or, when the parent tests
    a contribution, from the contribution to the chance. The curve is P(every instalment paid | contribution c): the
    share of the scenarios whose own contribution needed (c*) is at most c, exact, on the static glide path."""
    plan, m, o = v["plan"], v["mc"], v["mc"]["opt"]
    sy, n, unit = v["start_year"], plan.n_inst, per(inputs["frequency"])
    start = f"Jan {sy}"
    every = f"all {NUM_WORDS[n].lower()}"
    scen = f"the {m['n_paths']:,} scenarios" + (f" re-run from {start}" if v["complete"] else "")
    goal = (f"Goal: {eur(plan.goal)} in {sy} euros, paid in {NUM_WORDS[n].lower()} yearly instalments from "
            f"{mon(plan.t(1))}")
    if c["goal_mode"] == "estimate":
        goal += (f", the estimated cost of {n} years at a {UNI_LABELS[c['uni_type']].lower()} university, "
                 f"{LIVING_LABELS[c['living']].lower()}")
    notes = []
    if v["complete"]:
        notes.append(f"With hindsight, exactly {eur(v['cstar']['exact'])} a {unit} from {start} would have paid "
                     f"{every} instalments on the path that really happened.")
    if v["rule"] == "dynamic":
        notes.append("The contribution needed is computed on the static glide path, because with the dynamic option it "
                     "depends on when each scenario locks in. The rest of this tab uses the dynamic option.")
    with st.container(key=f"opt_{i}"):
        left, right = st.columns([1, 1.1], gap="large")
        with left:
            if inputs["mode"] == "optimize":
                show(f"<div class='esp-opt'><div class='lab'>Contribution needed</div>"
                     f"<div class='big'>{big_eur(c['contribution'], '/ ' + unit)}</div>"
                     f"<p class='say'>From {start} to the first instalment, this pays {every} instalments in full in at "
                     f"least <b>{c['confidence']:.0%}</b> of {scen}.</p></div>")
                keep(f"conf_{i}", st.radio(
                    "How sure do you want to be?", CONFIDENCE, index=CONFIDENCE.index(c["confidence"]),
                    format_func=lambda q: f"{q:.0%}", horizontal=True, key=f"conf_{i}",
                    captions=[eur(up(o["levels"][q])) for q in CONFIDENCE],
                    help="The share of the scenarios in which every instalment is paid in full. Being surer costs more."))
            else:
                cells = "".join(f"<div class='c'><div class='q'>{q:.0%}</div><div class='a'>{eur(up(o['levels'][q]))}"
                                "</div></div>" for q in CONFIDENCE)
                show(f"<div class='esp-opt'><div class='lab'>Chance of paying {every}</div>"
                     f"<div class='big'>{prob(m['summary']['p_full'])}</div>"
                     f"<p class='say'>With <b>{eur(c['contribution'])} a {unit}</b> from {start}, across {scen}.</p>"
                     f"<div class='esp-lv'>{cells}</div></div><p class='esp-goal'><span class='k'>Contribution needed "
                     f"for each level of confidence, a {unit} from {start}.</span></p>")
            show(f"<p class='esp-goal'>{esc(goal)}.</p>"
                 + "".join(f"<p class='esp-goal'><span class='k'>{esc(x)}</span></p>" for x in notes))
        with right:
            plot(fig_success(v, c, inputs), key=f"success_{v['name']}")
            show(f"<p class='esp-cap'>Chance of paying {every} instalments in full for each contribution paid from "
                 f"{start}. The dot is the plan in this tab.</p>")


def fig_success(v: dict, c: dict, inputs: dict) -> go.Figure:
    o, unit = v["mc"]["opt"], per(inputs["frequency"])
    x, p = o["x"], o["p"]
    cx, cy = float(c["contribution"]), float(o["p_now"])
    fig = go.Figure()
    glow(fig, x, p, VIOLET, name="Chance",
         hover=f"EUR %{{x:,.0f}} a {unit}<br>%{{y:.1%}} of scenarios pay every instalment<extra></extra>")
    fig.add_trace(go.Scatter(x=[cx, cx, x[0]], y=[0.0, cy, cy], mode="lines", hoverinfo="skip",
                             line=dict(color=INK2, width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=[cx], y=[cy], mode="markers", hoverinfo="skip",
                             marker=dict(size=11, color=VIOLET, line=dict(color=PANEL, width=2.5))))
    style_figure(fig, height=280, y_format=".0%", y_range=[0, 1.04])
    fig.update_xaxes(hoverformat=",.0f", tickformat=",.0f", tickprefix="EUR ", range=[float(x[0]), float(x[-1])],
                     title=dict(text=f"Contribution per {unit}", font=dict(color=MUTED, size=12)))
    fig.update_layout(hovermode="x")
    return fig


def render_cost(v: dict, c: dict, data: engine.MarketData) -> None:
    plan, sy, n = v["plan"], v["start_year"], v["plan"].n_inst
    prices = mon(data.dates[-1] - engine.MONTH)
    rows = []
    for u in engine.UNI_TYPES:
        for liv in LIVING_LABELS:
            a = engine.annual_cost(data, u, liv == "away")
            rows.append({"name": f"{UNI_LABELS[u]}, {LIVING_LABELS[liv].lower()}",
                         "cells": [money(a["tuition"]), money(a["living"]), money(a["total"]), money(n * a["total"])],
                         "strong": c["goal_mode"] == "estimate" and (u, liv) == (c["uni_type"], c["living"])})
    if c["goal_mode"] == "estimate":
        a = engine.annual_cost(data, c["uni_type"], c["living"] == "away")
        text = (f"The goal is {n} years at {eur(a['total'])} a year at {prices} prices, {eur(n * a['total'])} in all, "
                f"which is <b>{eur(plan.goal)} in {sy} euros</b>, the unit the app works in.")
    else:
        to_today = (engine.price_level(data, data.dates[-1] - engine.MONTH)
                    / engine.price_level(data, plan.t0 - engine.MONTH))
        text = (f"Your goal of {eur(plan.goal)} in {sy} euros is <b>{eur(plan.goal * to_today)} at {prices} prices</b>, "
                f"or {eur(plan.goal * to_today / n)} a year for {n} years.")
    section("", f"What one year of university costs in Italy at {prices} prices: tuition for the type of university, "
                "and living costs for a student who lives at home or away from home.")
    show(table_html(["University and living", "Tuition (EUR)", "Living (EUR)", "One year (EUR)", f"{n} years (EUR)"],
                    rows) +
         f"<p class='esp-x'>{text} Each instalment is raised with euro-area inflation, so it pays one year at {prices} "
         "prices carried to its payment date.</p>"
         "<p class='esp-cap'>Tuition: average fee per paying student in 2024/25 (MUR-USTAT), EUR 1,550 at state "
         "universities and EUR 8,537 at non-state ones (online universities excluded), plus about EUR 156 of regional "
         "tax and stamp duty. Living: average yearly spending of a student living at home or away from home "
         "(UDU-Federconsumatori survey, 2023), less the average fee then paid. Each figure is moved to "
         f"{prices} prices with the euro-area HICP. {esc(ALMALAUREA)} A given university or city can cost much more "
         "or much less.</p>")


def fig_fr(v: dict) -> go.Figure:
    plan, fr = v["plan"], v["mc"]["fr"]
    i0 = int(plan.inst_idx[0])
    d = plan.dates[:i0]
    fig = go.Figure()
    hover = "%{y:.0%}"
    if v["complete"]:
        glow(fig, d, fr["hist"], BLUE, name="Funding ratio", hover=hover)
    else:
        fan, k0 = fr["fan"], min(v["n_hist"], i0 - 1)
        x = d[k0:]
        fig.add_trace(go.Scatter(x=x, y=fan[2, k0:], mode="lines", line=dict(width=0, color=BLUE),
                                 name="90th percentile", hovertemplate=hover))
        fig.add_trace(go.Scatter(x=x, y=fan[0, k0:], mode="lines", line=dict(width=0, color=BLUE), fill="tonexty",
                                 fillcolor=rgba(BLUE, 0.16), name="10th percentile", hovertemplate=hover))
        glow(fig, x, fan[1, k0:], BLUE, name="Median scenario", hover=hover)
        fig.add_trace(go.Scatter(x=d[:k0 + 1], y=fan[1, :k0 + 1], mode="lines", line=dict(color=INK, width=2),
                                 name="Real data", hovertemplate=hover))
        if v["end"] < d[-1]:
            fig.add_vline(x=v["end"], line=dict(color=INK2, width=1))
    fig.add_hline(y=1.0, line=dict(color=MUTED, width=1, dash="dot"))
    if v["rule"] == "dynamic":
        fig.add_hline(y=v["lock_fr"], line=dict(color="#B4A5FF", width=1.2, dash="dash"))
        if v["complete"] and v["lock_hist"] is not None:
            fig.add_vline(x=v["lock_hist"], line=dict(color="#B4A5FF", width=1, dash="dash"))
    return style_figure(fig, height=310, y_title="Funding ratio", y_format=".0%")


def render_funding(v: dict) -> None:
    plan, m = v["plan"], v["mc"]
    ms, fr, n, t1 = m["summary"], m["fr"], plan.n_inst, plan.t(1)
    lock = pct(v["lock_fr"], 0)
    section("", "The funding ratio is the portfolio's value divided by the capital still required: the instalments "
                "not yet paid, at that date's prices. At 100% the money already saved would pay every instalment at "
                "today's prices; future returns and contributions are left out. The chart runs to the first instalment.")
    items = ([("Funding ratio", BLUE, "solid")] if v["complete"] else
             [("Real data", INK, "solid"), ("Median scenario", BLUE, "solid"),
              ("10% to 90% of scenarios", rgba(BLUE, 0.25), "area")])
    items.append(("100%: everything still due is saved", MUTED, "dot"))
    if v["rule"] == "dynamic":
        items.append((f"Lock-in threshold, {lock}", "#B4A5FF", "dash"))
    legend(items)
    plot(fig_fr(v), key=f"fr_{v['name']}")
    cells = []
    if v["complete"]:
        cells.append((pct(fr["fr1"], 0), f"at the first instalment ({mon(t1)}): wealth just before it against all {n} "
                                         "instalments at that date's prices"))
        if v["rule"] == "dynamic":
            k = v["lock_hist"]
            cells.append((mon(k), f"when the portfolio locked in: the funding ratio had reached {lock} at that January "
                                  "rebalancing") if k is not None else
                         ("Never", f"locked in: the funding ratio never reached {lock} at a January rebalancing"))
    else:
        status = v["status"]
        if status and _finite(status["funding_ratio"]):
            cells.append((pct(status["funding_ratio"], 0), f"today ({mon(status['as_of'])})"))
        cells.append((pct(ms["fr1_p50"], 0), f"median at the first instalment; 10% to 90% of the scenarios: "
                                             f"{pct(ms['fr1_p10'], 0)} to {pct(ms['fr1_p90'], 0)}"))
        cells.append((prob(ms["p_fr1_ge1"]), "of the scenarios reach 100% by the first instalment"))
        if v["rule"] == "dynamic" and ms.get("p_locked") is not None:
            mb = ms.get("lock_months_before_p50")
            cells.append((prob(ms["p_locked"]), "of the scenarios lock in" +
                          (f", a median of {int(round(mb))} months before the first instalment" if _finite(mb) else "")))
    show("<div class='esp-mini'>" + "".join(f"<div class='c'><div class='v'>{a}</div><div class='l'>{esc(b)}</div></div>"
                                          for a, b in cells) + "</div>")
    if v["rule"] == "dynamic":
        show("<p class='esp-x'>With the dynamic option the funding ratio is checked at each January rebalancing; once it "
             "reaches the threshold, the portfolio moves to the final mix and keeps it until university. This protects "
             "what is already saved, at the cost of the extra return that shares might still have earned.</p>")


def render_stress(v: dict, rows: list, c: dict, data: engine.MarketData) -> None:
    m, ms, sy = v["mc"], v["mc"]["summary"], v["start_year"]
    q = c.get("confidence") or DEFAULT_CONFIDENCE
    section("", f"How the plan holds up if the economy turns, and in a few what-if cases. Each case re-runs the "
                f"{m['n_paths']:,} scenarios on the same random draws as the base case, so a difference is the effect "
                "of the change, not chance.", tag="Hypothetical scenarios, not forecasts")
    base = {"label": "Base case", "detail": "The scenarios of this tab, with this plan", "p_short": ms["p_short"],
            "c": {x: ms[f"c_p{round(100 * x)}"] for x in CONFIDENCE}}
    cases = [base] + rows
    top = max(r["p_short"] for r in cases)
    hi = next(x for x in (0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.0) if top <= x + 1e-12)
    base_c = up(base["c"][q])
    out = [f"<div class='r hd'><div>Case</div><div class='hb'>Risk of missing an instalment (bar from 0 to "
           f"{pct(hi, 0)})</div><div class='p'>Risk</div><div class='c'>Contribution for {q:.0%}</div></div>"]
    for r in cases:
        cq = up(r["c"][q])
        delta = "" if r is base else f"<span class='dl'>{'+' if cq >= base_c else MINUS}{eur(abs(cq - base_c))}</span>"
        out.append(f"<div class='r{' base' if r is base else ''}'><div><div class='n'>{esc(cap(r['label']))}</div>"
                   f"<div class='d'>{esc(r['detail'])}</div></div>"
                   f"<div class='bar'><i style='width:{100.0 * min(r['p_short'] / hi, 1.0):.1f}%'></i></div>"
                   f"<div class='p'>{prob(r['p_short'])}</div><div class='c'>{eur(cq)}{delta}</div></div>")
    show(f"<div class='esp-st'>{''.join(out)}</div>")
    stt = states_table(data, data.fingerprint())
    parts = [f"{s} {int(stt.loc[s, 'months'])} months (shares {pct(stt.loc[s, 'equity_ann'])} a year, bonds "
             f"{pct(stt.loc[s, 'bonds_ann'])}, inflation {pct(stt.loc[s, 'infl_ann'])})" for s in engine.STATES]
    rec = (" In this sample shares rose in the recession months, because markets recovered before the economy did; "
           "a different recession could hurt more." if stt.loc["recession", "equity_ann"] > 0 else "")
    show(f"<p class='esp-x'>Risk is the share of the scenarios in which at least one instalment is not paid in full; the "
         f"last column is the contribution from Jan {sy} that pays every instalment in {q:.0%} of them. The economic "
         f"states label the months of {mon(data.dates[1])} to {mon(data.dates[-1])}: recession as dated by the "
         "CEPR-EABCN committee, high inflation when euro-area inflation over the past 12 months was at least "
         f"{engine.HIGH_INFLATION:.0%}, expansion otherwise: {esc(and_list(parts))}.{rec} A state with few months "
         "repeats the same months many times.</p>")


def render_child(v: dict, c: dict, inputs: dict, data: engine.MarketData, stress: list | None, i: int) -> None:
    if c["age"] == c["uni_age"]:
        st.warning(f"University starts in {v['start_year']}, the start year: there are only nine months of saving "
                   "before the first instalment.")
    plan, m, n, sy = v["plan"], v["mc"], v["plan"].n_inst, v["start_year"]
    ms, fr = m["summary"], m["fr"]
    every = f"all {NUM_WORDS[n].lower()}"
    prices = mon(data.dates[-1] - engine.MONTH)
    render_phase(v)
    render_optimizer(v, c, inputs, i)
    render_status(v)
    render_kpis(v, c, inputs)
    render_payouts(v, c)
    show("<div style='height:.9rem'></div>")
    # Windows that open and close; each label carries the number that answers its question.
    if c["goal_mode"] == "estimate":
        a = engine.annual_cost(data, c["uni_type"], c["living"] == "away")["total"]
        cost = f"{UNI_LABELS[c['uni_type']]}, {LIVING_LABELS[c['living']].lower()}: {eur(a)} a year at {prices} prices"
    else:
        totals = [engine.annual_cost(data, u, away)["total"] for u in engine.UNI_TYPES for away in (False, True)]
        cost = f"from {eur(min(totals))} to {eur(max(totals))} a year at {prices} prices"
    with st.expander(f"University costs *{cost}*", key=f"w_cost_{i}"):
        render_cost(v, c, data)
    status = v["status"]
    if v["complete"]:
        fr_txt = f"{pct(fr['fr1'], 0)} at the first instalment"
    elif status and _finite(status["funding_ratio"]) and plan.t(1) > v["end"]:
        fr_txt = f"{pct(status['funding_ratio'], 0)} today, median {pct(ms['fr1_p50'], 0)} at the first instalment"
    else:
        fr_txt = f"median {pct(ms['fr1_p50'], 0)} at the first instalment"
    with st.expander(f"Funding ratio *{fr_txt}*", key=f"w_fr_{i}"):
        render_funding(v)
    if stress:
        worst = max(r["p_short"] for r in stress)
        with st.expander(f"Economic states and what-if *risk of missing an instalment: {prob(ms['p_short'])} in the "
                         f"base case, {prob(worst)} in the worst case*", key=f"w_stress_{i}"):
            render_stress(v, stress, c, data)
    with st.expander("Allocation changes *each January: the planned glide path and the market drift*", key=f"w_log_{i}"):
        render_log(v)
    if v["hist"] is not None:
        s, b1 = v["table"].loc["Strategy"], v["table"].loc["B1"]
        growth = (f"{pct(s['cagr'])} a year after costs, 60/40 benchmark {pct(b1['cagr'])}" if v["complete"] else
                  f"so far, {v['n_hist']} months of real data")
        with st.expander(f"Growth of the portfolio *{growth}*", key=f"w_growth_{i}"):
            render_growth(v)
    as_of = pd.Timestamp(status["as_of"]) if status else plan.dates[v["n_hist"]]
    w_eq = plan.targets[int(plan.dates.get_loc(as_of)), 0]
    with st.expander(f"Investment mix *target at {mon(as_of)}: {w_eq:.0%} equity*", key=f"w_mix_{i}"):
        render_mix(v, inputs)
    mc = (f"What else could have happened *{prob(ms['p_full'])} of the scenarios re-run from Jan {sy} pay {every}*"
          if v["complete"] else
          f"What could happen next *median wealth at the first instalment {eur(ms['w1_real_p50'])} in {sy} euros*")
    with st.expander(mc, key=f"w_mc_{i}"):
        render_mc(v, data)
    if v["table"] is not None:
        s = v["table"].loc["Strategy"]
        with st.expander(f"Statistics *volatility {pct(s['vol'])}, Sharpe ratio {ratio(s['sharpe'])}, maximum drawdown "
                         f"{pct(s['max_dd'])}*", key=f"w_stats_{i}"):
            render_tables(v)


# ---------------------------------------------------------------------------------------------
# Family tab, prices, downloads, footer
def render_family(views: dict, errors: dict) -> None:
    section("Family summary",
            "Totals across the children. Each child has a separate portfolio, so the family view only adds up the "
            "children's results. Amounts are in the money of each date.")
    if not views:
        show("<p class='esp-lead'>Correct the inputs in the sidebar to see the totals.</p>")
        return
    fam = engine.family_totals({name: v["family_input"] for name, v in views.items()})
    tot = fam.loc["Family total"]
    n_due = sum(v["plan"].n_inst for v in views.values())
    cards = [kpi("Total contributions", big_eur(tot["contributions"]), "Everything paid in, all children together"),
             kpi("Wealth at the first instalments", big_eur(tot["wealth_t1"]),
                 "Each child's portfolio just before their first payment, added up"),
             kpi("Instalments due", big_eur(tot["due"]), f"{n_due} instalments in total, raised with inflation"),
             kpi("Left over or short", big_eur(tot["net"]), "After every child's last instalment; a minus sign means short")]
    show(f"<div class='esp-fam'>{''.join(cards)}</div>")
    paid_col = "All three paid" if all(v["plan"].n_inst == 3 for v in views.values()) else "All instalments paid"
    cols = ["Child", "Contributions (EUR)", "Wealth at 1st instalment (EUR)", "Instalments due (EUR)",
            "Left over or short (EUR)", paid_col]
    body = []
    for name, r in fam.iterrows():
        if name == "Family total":
            body.append({"name": "Family total", "cells": [money(r["contributions"]), money(r["wealth_t1"]),
                                                           money(r["due"]), money(r["net"]), ""], "strong": True})
            continue
        v = views[name]
        paid = ("Yes" if r["p_full"] == 1 else "No") if v["complete"] else f"{prob(r['p_full'])} of scenarios"
        body.append({"name": name, "cells": [money(r["contributions"]), money(r["wealth_t1"]), money(r["due"]),
                                             money(r["net"]), paid]})
    show(table_html(cols, body) +
         "<p class='esp-x'>For a child whose plan runs past the end of the data, the amounts are the medians of the "
         "scenarios. Adding medians gives a simple guide to the family total, not its median.</p>")
    if errors:
        show(f"<p class='esp-cap'>Not included: {esc(', '.join(errors))} (see the message in that tab).</p>")


def fig_prices(data: engine.MarketData) -> go.Figure:
    m = data.monthly
    fig = go.Figure()
    for a in ("cash", "bonds", "equity"):
        s = m[f"p_{a}"] / m[f"p_{a}"].iloc[0] * 100.0
        fig.add_trace(go.Scatter(x=m.index, y=s, mode="lines", name=engine.TICKERS[a],
                                 line=dict(color=PRICE_COLORS[a], width=2.2 if a == "equity" else 1.8),
                                 hovertemplate="%{y:.0f}"))
    fig.add_hline(y=100, line=dict(color="#3A3F5C", width=1, dash="dot"))
    return style_figure(fig, height=330, y_title="Value of 100 invested", y_format=",.0f")


def render_prices(data: engine.MarketData) -> None:
    stats = asset_table(data, data.fingerprint())
    eq, bd = stats.loc[engine.TICKERS["equity"]], stats.loc[engine.TICKERS["bonds"]]
    section("",
            "Prices in euros, each set to 100 at the start. Ups and downs are normal, above all for shares: IWDA grew "
            f"the most, {pct(eq['cagr'])} a year, but at its worst it was {pct(-eq['max_dd'])} below its previous peak, "
            f"and in 2022 even the bond ETF lost {pct(-bd['ret_2022'])} when interest rates rose. A fall like that just "
            "before university would leave no time to recover. This is why the portfolio moves out of shares, and then "
            "out of bonds, as university approaches.")
    legend([(f"{engine.TICKERS[a]} · {ASSET_LABELS[a]}", PRICE_COLORS[a], "solid") for a in engine.ASSETS])
    plot(fig_prices(data), key="prices")
    cols = ["ETF", "Return a year", "Volatility", "Worst fall", "Worst month", "2022"]
    body = [{"name": f"{engine.TICKERS[a]} · {ASSET_LABELS[a]}", "color": PRICE_COLORS[a],
             "cells": [pct(r["cagr"]), pct(r["vol"]), pct(r["max_dd"]), pct(r["worst_month"]), pct(r["ret_2022"])]}
            for a in engine.ASSETS for r in [stats.loc[engine.TICKERS[a]]]]
    show(table_html(cols, body) +
         "<p class='esp-x'>The worst fall is the largest drop from a peak to a later low. The cash-like ETF (XEON) "
         "lost a little every year from 2015 to 2021, when euro interest rates were below zero.</p>")


def summary_frame(views: dict, inputs: dict, data: engine.MarketData) -> pd.DataFrame:
    by_name = {c["name"]: c for c in inputs["children"]}
    dynamic = inputs["rule"] == "dynamic"
    rows = []
    for name, v in views.items():
        plan, c, m = v["plan"], by_name[name], v["mc"]
        estimate = c["goal_mode"] == "estimate"
        row = {"child": name, "start_year": v["start_year"], "age_in_start_year": c["age"], "university_age": c["uni_age"],
               "years_of_study": plan.n_inst, "goal_source": "estimate" if estimate else "own amount",
               "university_type": c["uni_type"] if estimate else "", "student_lives": c["living"] if estimate else "",
               "goal_eur_start_year": c["goal"], "mode": MODES[inputs["mode"]].lower(),
               "confidence": c["confidence"] if inputs["mode"] == "optimize" else None,
               "contribution_eur": c["contribution"], "frequency": inputs["frequency"],
               "risk_level": inputs["profile"], "glide_path": RULE_LABELS[inputs["rule"]].lower(),
               "lock_in_funding_ratio": inputs["lock_fr"] if dynamic else None,
               "first_instalment": f"{plan.t(1):%Y-%m-%d}", "last_instalment": f"{plan.t(plan.n_inst):%Y-%m-%d}",
               "results": "historical" if v["complete"] else f"historical to {v['end']:%Y-%m}, then Monte Carlo",
               "months_historical": v["n_hist"], "months_simulated": plan.T - v["n_hist"],
               "contributions_total_eur": float(plan.contrib.sum())}
        if v["table"] is not None:
            s = v["table"].loc["Strategy"]
            for k in ("ann_mean", "cagr", "cagr_real", "vol", "max_dd", "sharpe", "alpha", "alpha_t", "beta", "ir"):
                row[f"strategy_{k}"] = float(s[k])
            row["b1_cagr"] = float(v["table"].loc["B1", "cagr"])
        levels = m["opt"]["levels"]
        if v["complete"]:
            s = v["table"].loc["Strategy"]
            row.update({"wealth_first_instalment_eur": float(s["wealth_t1"]),
                        "wealth_first_instalment_eur_start_year": float(s["wealth_t1_real"]),
                        "instalments_paid_in_full": int(s["n_full"]), "shortfall_eur": float(s["shortfall"]),
                        "surplus_eur": float(s["surplus"]), "net_eur_start_year": float(s["net_real"]),
                        "irr": float(s["irr"]), "funding_ratio_first_instalment": m["fr"]["fr1"],
                        "contribution_needed_exact_eur": v["cstar"]["exact"],
                        "mc_from_start_p_full": m["p_full"], "mc_from_start_wealth_percentile": m["w1_pct"],
                        "mc_from_start_net_percentile": m["net_pct"]})
            if dynamic:
                row["locked_in"] = f"{v['lock_hist']:%Y-%m-%d}" if v["lock_hist"] is not None else "never"
        else:
            ms = m["summary"]
            row.update({"mc_p_full": ms["p_full"], "mc_p_short": ms["p_short"],
                        "mc_expected_shortfall_eur_start_year": ms["exp_short_real"],
                        "mc_wealth_first_instalment_p10_eur_start_year": ms["w1_real_p10"],
                        "mc_wealth_first_instalment_p50_eur_start_year": ms["w1_real_p50"],
                        "mc_wealth_first_instalment_p90_eur_start_year": ms["w1_real_p90"],
                        "funding_ratio_today": v["status"]["funding_ratio"] if v["status"] else None,
                        "mc_funding_ratio_first_instalment_p10": ms["fr1_p10"],
                        "mc_funding_ratio_first_instalment_p50": ms["fr1_p50"],
                        "mc_funding_ratio_first_instalment_p90": ms["fr1_p90"],
                        "contribution_needed_p50_eur": v["cstar"]["p50"], "contribution_needed_p80_eur": v["cstar"]["p80"]})
            if dynamic:
                row.update({"mc_p_locked_in": ms.get("p_locked"),
                            "mc_lock_in_months_before_first_instalment_p50": ms.get("lock_months_before_p50")})
        row.update({"contribution_needed_p90_eur": levels[0.9], "contribution_needed_p95_eur": levels[0.95]})
        row.update({"mc_paths": m["n_paths"], "mc_seed": engine.MC_SEED, "engine_version": engine.ENGINE_VERSION,
                    "engine_hash": engine.engine_hash(), "data_fingerprint": data.fingerprint(), "data_source": data.source})
        rows.append(row)
    return pd.DataFrame(rows)


def monthly_frame(views: dict) -> pd.DataFrame:
    frames = []
    for name, v in views.items():
        plan, hist, nh, fan = v["plan"], v["hist"], v["n_hist"], v["mc"]["fan"]
        n = plan.T + 1
        df = pd.DataFrame({"child": name, "date": plan.dates.strftime("%Y-%m-%d"),
                           "phase": np.where(np.arange(n) <= nh, "historical", "simulated"),
                           "contribution_eur": plan.contrib})
        for i, a in enumerate(engine.ASSETS):
            df[f"target_{a}"] = plan.targets[:, i]
        if hist is not None:
            k = hist.plan.T + 1
            pad = np.full(n - k, np.nan)
            due = engine.instalments_due(hist.plan, hist.hicp_lag)
            df["instalment_due_eur"] = np.r_[due, pad]
            df["paid_out_strategy_eur"] = np.r_[hist.runs["Strategy"].pout[0], pad]
            for key, run in hist.runs.items():
                df[f"value_{key}_eur"] = np.r_[run.V[0], pad]
            for key, run in hist.runs.items():
                df[f"return_{key}"] = np.r_[np.nan, run.twr[0], pad]
            df["risk_free_return"] = np.r_[hist.rf, pad]
            df["inflation"] = np.r_[hist.infl, pad]
            w = hist.runs["Strategy"].w_end[0]
            for i, a in enumerate(engine.ASSETS):
                df[f"held_{a}"] = np.r_[w[:, i], pad]
        label = "scenarios_from_start" if v["complete"] else "scenarios"
        for q, row in zip((10, 50, 90), fan):
            df[f"{label}_p{q}_eur_start_year"] = row
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def render_downloads(views: dict, inputs: dict, data: engine.MarketData) -> None:
    section("Download the results",
            "Two CSV files. The summary has one row per child: inputs, statistics, outcome, contribution needed and the "
            "Monte Carlo results. The monthly detail has one row per child and month-end: contributions, instalments, "
            "the value and monthly return of the strategy and of each benchmark, the risk-free rate, inflation, the "
            "target and actual weights and the scenario percentiles.")
    if not views:
        return
    c1, c2 = st.columns(2)
    c1.download_button("Download summary (CSV)", summary_frame(views, inputs, data).to_csv(index=False),
                       file_name="education_savings_summary.csv", mime="text/csv", on_click="ignore",
                       key="dl_summary", width="stretch")
    c2.download_button("Download monthly detail (CSV)", monthly_frame(views).to_csv(index=False),
                       file_name="education_savings_monthly.csv", mime="text/csv", on_click="ignore",
                       key="dl_monthly", width="stretch")


REPRO_LABELS = {"ann_mean": "Average return", "vol": "Volatility", "sharpe": "Sharpe ratio", "alpha": "Alpha",
                "beta": "Beta", "ir": "Information ratio", "max_dd": "Maximum drawdown", "surplus_eur": "Surplus (EUR)",
                "n_full": "Instalments paid in full"}


def render_repro(data: engine.MarketData, expected: dict | None) -> None:
    with st.expander("Reproducibility check"):
        fp = data.fingerprint()
        app = {"engine_version": engine.ENGINE_VERSION, "engine_hash": engine.engine_hash(), "data_fingerprint": fp,
               "metrics": repro_metrics(data, fp)}
        show("<p class='esp-lead'>The app imports the same engine.py as the notebook. This check recomputes the flagship "
             "results (two children aged 6 and 4 in 2010, Balanced, EUR 200 a month, goal EUR 30,000) and compares "
             "them with the values the notebook saved in data/reproducibility.json.</p>")
        if expected is None:
            show("<p class='esp-lead'>data/reproducibility.json was not found, so there is nothing to compare with.</p>")
            return
        diffs = []
        top = [("Engine version", app["engine_version"], expected.get("engine_version")),
               ("engine.py SHA-256 (first 16 characters)", app["engine_hash"], expected.get("engine_hash")),
               ("Data fingerprint", app["data_fingerprint"], expected.get("data_fingerprint"))]
        rows = []
        for label, a, b in top:
            same = a == b
            if not same:
                diffs.append(f"{label}: app {a}, notebook {b}")
            rows.append({"name": label, "cells": [f"<span class='esp-code'>{esc(a)}</span>",
                                                  f"<span class='esp-code'>{esc(b)}</span>", "same" if same else "different"]})
        for child, vals in app["metrics"].items():
            want = expected.get("metrics", {}).get(child, {})
            for k, a in vals.items():
                b = want.get(k)
                same = b is not None and abs(float(a) - float(b)) <= 1e-9
                if not same:
                    diffs.append(f"{child}, {REPRO_LABELS.get(k, k)}: app {a}, notebook {b}")
                rows.append({"name": f"{child} · {REPRO_LABELS.get(k, k)}",
                             "cells": [f"<span class='esp-code'>{a:.6f}</span>",
                                       f"<span class='esp-code'>{'n/a' if b is None else f'{float(b):.6f}'}</span>",
                                       "same" if same else "different"]})
        if not diffs:
            head = (f"<div class='esp-ok'>{ICON_TICK}Identical to the notebook: same engine file, same data and the same "
                    "flagship results.</div>")
        else:
            head = (f"<div class='esp-ok bad'>{ICON_CROSS}{len(diffs)} difference{'s' if len(diffs) > 1 else ''} from the "
                    "notebook</div><ul style='font-size:.85rem;color:#B4B8CA'>" +
                    "".join(f"<li>{esc(d)}</li>" for d in diffs) + "</ul>")
            if app["data_fingerprint"] != expected.get("data_fingerprint"):
                head += ("<p class='esp-x'>The data differ from those the notebook used. This happens when Yahoo Finance "
                         "revises past prices after the notebook was run: the live download then returns slightly "
                         "different numbers. The snapshot in data/snapshot_monthly.csv reproduces the notebook's data "
                         "exactly.</p>")
        show(head + table_html(["Item", "App", "Notebook", ""], rows) +
             f"<p class='esp-cap'>Data source: {esc(data.source)}. " + " ".join(esc(n) for n in data.notes) + "</p>")


def render_footer(data: engine.MarketData) -> None:
    profiles = "; ".join(f"{p} {engine.PROFILES[p]['e_max']:.0%} to {engine.PROFILES[p]['e_end']:.0%}"
                         for p in engine.PROFILES)
    how = [
        "<b>One portfolio per child.</b> Each child has a separate goal, horizon, contributions and investments. This is "
        "a modelling simplification: a family may save jointly, but separate portfolios show the needs of children of "
        "different ages more clearly.",
        "<b>Goal.</b> The parent's own amount, or an estimate: one year at a public or private university, living at "
        "home or away from home (Italian averages, moved to the latest prices with euro-area inflation), times the "
        "years of study.",
        "<b>Contribution.</b> Found by the optimizer for the level of confidence chosen, or set by the parent to test it.",
        "<b>Three ETFs:</b> IWDA (shares of developed countries worldwide), SXRP (euro-area government bonds, 3 to 7 "
        "years) and XEON (a fund that earns the euro overnight interest rate, close to cash). All three reinvest their "
        "income.",
        f"<b>Glide path.</b> The share in equity stays at the profile's starting level until 10 years before the first "
        f"instalment, then falls in a straight line ({profiles}). In the last 3 years the rest moves from bonds into "
        "cash, and the final mix is held while the instalments are paid.",
        f"<b>Dynamic option.</b> At each January rebalancing the funding ratio is compared with a threshold "
        f"({engine.LOCK_FR:.0%} unless changed); once it is reached, the portfolio moves to the final mix and keeps it "
        "until university.",
        "<b>Rebalancing.</b> Once a year, at the end of January, the portfolio is brought back to the target for the time "
        "left. In between, new contributions are invested at the target mix.",
        f"<b>Costs.</b> {engine.TC:.2%} of every amount bought or sold. The funds' own yearly fees are already in their "
        "prices.",
        "<b>Instalments.</b> One for each year of study (three unless changed), at the end of September of each year "
        "from the one in which the child reaches the university age. Each is an equal share of the goal, raised with euro-area inflation (HICP, "
        "latest published month).",
        "<b>Benchmarks.</b> B1: 60% IWDA and 40% SXRP, rebalanced every January, with the same costs. B2: a bank savings "
        "account earning the ECB average rate on household savings deposits. B3: the strategy's starting mix, never "
        "changed, which isolates the effect of the glide path. All three get the same contributions and pay the same "
        "instalments.",
    ]
    stats = [
        ("Average return", "12 times the average monthly return."),
        ("Compound return", "The steady yearly growth rate that gives the same end value (CAGR). After inflation: the "
                            "same in constant prices."),
        ("Volatility", "How much returns swing, per year. In about two years out of three the return lands within one "
                       "volatility of its average."),
        ("Maximum drawdown", "The largest fall from a peak to a later low."),
        ("Sharpe ratio", "Return above the risk-free rate (EONIA, then €STR) for each unit of volatility."),
        ("Alpha", "The yearly return not explained by moving with the 60/40 benchmark (B1)."),
        ("Beta", "How much the portfolio moves, on average, when B1 moves by 1 (not annualised)."),
        ("Information ratio", "The average return above B1 per unit of difference between the two."),
        ("Contribution needed", "The constant amount, paid from the start of the plan, that pays every instalment: "
                                "exactly on the path that really happened, when the whole plan is in the past; "
                                "otherwise in a chosen share of the scenarios."),
        ("Contribution optimizer", "For a level of confidence, say 80%, the contribution that pays every instalment in "
                                   "80% of the scenarios: the 80th percentile, across the scenarios, of the contribution "
                                   "each scenario needs. It is exact, because a scenario pays everything exactly when the "
                                   "contribution is at least its own need. It uses the static glide path."),
        ("Chance of paying every instalment", "The share of the Monte Carlo scenarios in which every instalment is paid "
                                              "in full."),
        ("Funding ratio", "The portfolio's value divided by the instalments still due, at that date's prices. At 100% "
                          "the money saved would pay every instalment at today's prices; future returns and "
                          "contributions are left out."),
        ("Economic states", f"Scenarios in which the last {engine.STATE_WINDOW} months before university come only from "
                            "months of recession, of expansion or of high inflation in the data."),
        ("What-if", "The scenarios re-run with one change: a 30% fall in shares, a pause in contributions, university "
                    "costs rising faster than inflation, or one more year of study. Same random draws as the base case."),
        ("Time-weighted returns", "All the statistics use returns that leave out the effect of contributions and "
                                  "instalments, so they measure the investments, not the timing of the cash flows."),
    ]
    limits = [
        "No taxes are included.",
        "Past performance does not guarantee future results.",
        "Monte Carlo results are scenarios, not predictions. They reshuffle the months of 2010 to 2026, a period of low "
        "interest rates and strong share markets, so they may be optimistic, and they ignore events that did not "
        "happen in those years.",
        "The cost estimate uses Italian national averages: a given university or city can cost much more or much less, "
        "and costs are assumed to grow with euro-area inflation unless a what-if says otherwise.",
        "The economic states are built from few months (about two years each for recession and high inflation), so "
        "their scenarios repeat the same months many times.",
        "Trades are assumed at month-end closing prices, with a flat cost of 0.10%.",
        "The savings-account rate after September 2026 repeats the September 2026 value.",
        "This is a course project, not investment advice.",
    ]
    show("<div class='esp-foot'></div>")
    with st.expander("How the strategy works *one portfolio per child, three ETFs, a glide path out of shares*",
                     key="w_how"):
        show("<div class='esp-cols'><ul>" + "".join(f"<li>{x}</li>" for x in how) + "</ul></div>")
    with st.expander("What the numbers mean *every statistic and indicator of the page, in plain words*",
                     key="w_terms"):
        show("<dl class='esp-dl'>" + "".join(f"<div><dt>{esc(k)}</dt><dd>{esc(d)}</dd></div>" for k, d in stats)
             + "</dl>")
    with st.expander("Limitations *no taxes; scenarios are not forecasts; not investment advice*", key="w_limits"):
        show("<div class='esp-cols'><ul>" + "".join(f"<li>{esc(x)}</li>" for x in limits) + "</ul></div>")


def render_links(data: engine.MarketData) -> None:
    repo, app = REPO_URL.split("://", 1)[-1], APP_URL.split("://", 1)[-1]
    show(f"<p class='esp-links'>Source code, notebook and run instructions<br><a href='{REPO_URL}' target='_blank'>{repo}</a>"
         f"<br>This app<br><a href='{APP_URL}' target='_blank'>{app}</a><br><br>Data: Yahoo Finance through yfinance "
         "(ETF prices) and the ECB Data Portal (interest rates, inflation, savings rate), "
         f"{mon(data.dates[0])} to {mon(data.dates[-1])}.<br>2270 Financial Modeling · Nova SBE · group AH · "
         f"engine {engine.ENGINE_VERSION}</p>")


# ---------------------------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Education Savings Portfolio for Parents", page_icon=":material/school:",
                       layout="wide", initial_sidebar_state="auto")
    st.html(CSS)
    inputs = sidebar()
    header()
    data = load_or_stop()
    expected = read_expected()
    data_banner(data, expected)
    fp = data.fingerprint()
    sy, freq, prof, rule, lock_fr = (inputs[k] for k in ("start_year", "frequency", "profile", "rule", "lock_fr"))
    prices = mon(data.dates[-1] - engine.MONTH)
    views, errors, stress = {}, {}, {}
    with st.spinner(f"Running {engine.MC_PATHS:,} scenarios for each child..."):
        for i, c in enumerate(inputs["children"]):
            if c["error"]:
                errors[c["name"]] = c["error"]
                continue
            try:
                if c["goal_mode"] == "estimate":
                    away = c["living"] == "away"
                    year = engine.annual_cost(data, c["uni_type"], away)["total"]
                    c["goal"] = float(round(engine.estimated_goal(data, sy, c["uni_type"], away, c["years"])))
                    c["note"].html(f"<p class='esp-note'>Estimated goal: <b>{eur(c['goal'])}</b> in {sy} euros, that is "
                                   f"{c['years']} years at {eur(year)} a year at {prices} prices.</p>")
                if inputs["mode"] == "optimize":
                    # The confidence is chosen in the child's tab, below; its value is already known at this point.
                    conf = st.session_state.get(f"conf_{i}", kept(f"conf_{i}", DEFAULT_CONFIDENCE))
                    c["confidence"] = conf if conf in CONFIDENCE else DEFAULT_CONFIDENCE
                    levels = optimizer_levels(data, fp, sy, c["name"], c["age"], c["uni_age"], c["goal"], freq, prof,
                                              c["years"])
                    c["contribution"] = up(levels[c["confidence"]])
                v = child_view(data, fp, sy, c["name"], c["age"], c["uni_age"], c["goal"], c["contribution"], freq,
                               prof, c["years"], rule, lock_fr)
                views[c["name"]] = v
                if not v["complete"]:
                    stress[c["name"]] = stress_view(data, fp, sy, c["name"], c["age"], c["uni_age"], c["goal"],
                                                    c["contribution"], freq, prof, c["years"], rule, lock_fr)
            except ValueError as exc:
                errors[c["name"]] = f"{c['name']}: {exc}"
            except Exception as exc:  # never show a traceback to a parent
                errors[c["name"]] = f"{c['name']}: this plan could not be computed ({type(exc).__name__}: {exc})."
    tabs = st.tabs([c["name"] for c in inputs["children"]] + ["Family"])
    for i, (tab, c) in enumerate(zip(tabs, inputs["children"])):
        with tab:
            if c["name"] in errors:
                st.error(errors[c["name"]])
                continue
            render_child(views[c["name"]], c, inputs, data, stress.get(c["name"]), i)
    with tabs[-1]:
        render_family(views, errors)
    show("<div style='height:1.4rem'></div>")
    eq = asset_table(data, fp).loc[engine.TICKERS["equity"]]
    with st.expander(f"How the three ETFs moved *{mon(data.dates[0])} to {mon(data.dates[-1])}: IWDA grew "
                     f"{pct(eq['cagr'])} a year, but at its worst it was {pct(-eq['max_dd'])} below its peak*",
                     key="w_prices"):
        render_prices(data)
    render_footer(data)
    render_downloads(views, inputs, data)
    render_repro(data, expected)
    render_links(data)


if __name__ == "__main__":
    main()
