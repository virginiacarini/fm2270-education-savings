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

OLIVE, INK, MUTED, LINE = "#66762A", "#1C1C1A", "#6B6B66", "#E4E4DF"
COLORS = {"Strategy": OLIVE, "B1": "#3F3F3A", "B2": "#A8A8A0", "B3": "#6B6B66"}
DASH = {"Strategy": "solid", "B1": "solid", "B2": "dot", "B3": "dash"}
ASSET_COLORS = {"equity": "#66762A", "bonds": "#C2CB8E", "cash": "#DCDCD5"}
PRICE_COLORS = {"equity": "#66762A", "bonds": "#A3AE68", "cash": "#A3A39B"}
ASSET_LABELS = {"equity": "Equity", "bonds": "Bonds", "cash": "Cash"}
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
    (client_outcome needs all three instalments, so only performance() is used)."""
    b1 = bt.runs["B1"].twr[0]
    return {name: engine.performance(run.twr[0], bt.rf[1:], bt.infl[1:], bench=None if name in ("B1", "B2") else b1)
            for name, run in bt.runs.items()}


@st.cache_resource(show_spinner=False)
def compute_lock() -> threading.Lock:
    """One Monte Carlo computation at a time across all visitors: each needs about 150 MB while it
    runs, so several at once could exceed the 1 GB of Streamlit Community Cloud. Each takes well
    under a second, so visitors hardly notice the queue."""
    return threading.Lock()


@st.cache_data(show_spinner=False, max_entries=64)
def child_view(_data: engine.MarketData, fingerprint: str, start_year: int, name: str, age: int, uni_age: int,
               goal: float, contribution: float, frequency: str, profile: str) -> dict:
    """Everything one child's tab shows. The 5,000 scenario paths (about 80 MB per child) are
    summarised here and dropped, so the cache only holds small arrays."""
    child = engine.Child(name=name, age=int(age), uni_age=int(uni_age), goal=float(goal),
                         contribution=float(contribution), frequency=frequency, profile=profile)
    with compute_lock():
        return _child_view(_data, child, int(start_year))


def _child_view(data: engine.MarketData, child: engine.Child, start_year: int) -> dict:
    name = child.name
    pr = engine.project_child(data, child, start_year)
    plan, hist = pr["plan"], pr["historical"]
    complete = pr["mc"] is None
    v = {"name": name, "plan": plan, "hist": hist, "complete": complete, "n_hist": int(pr["n_hist"]),
         "end": data.dates[-1], "start_year": int(start_year), "status": None, "log": None, "table": None}
    if hist is not None:
        v["status"] = engine.status_at(data, plan, hist.runs["Strategy"])
        v["log"] = engine.allocation_log(hist)
        v["table"] = engine.summary_table(hist) if complete else pd.DataFrame(_performance_rows(hist)).T

    # Monte Carlo. A plan that runs past the data continues from the portfolio actually held at
    # the end of the data (engine.project_child). A plan that lies entirely in the past is re-run
    # from its start on the same scenarios, as the notebook does for the flagship children.
    mc = engine.monte_carlo(data, plan, as_of=plan.t0) if complete else pr["mc"]
    run, paths, s = mc["runs"]["Strategy"], mc["paths"], mc["summary"]["Strategy"]
    m = {"as_of": plan.t0 if complete else data.dates[-1], "n_paths": int(run.V.shape[0]), "summary": s,
         "fan": engine.mc_fan(run, paths),
         "p_inst_full": (run.inst_short < 1e-6).mean(axis=0),
         "due_p50": np.median(run.inst_due, axis=0),
         "w1_nominal": np.percentile(run.v_inst[:, 0], (10, 50, 90))}
    if complete:
        v["cstar"] = {"exact": float(pr["cstar_hist"])}
        # Where the realised history falls among the scenarios: the notebook's "mc_flagship" cell, unchanged.
        o = engine.client_outcome(hist, "Strategy")
        i = plan.inst_idx
        defl = paths.hicp_lag[:, :1] / paths.hicp_lag
        w1r = run.v_inst[:, 0] * defl[:, i[0]]
        netr = run.surplus * defl[:, i[2]] - (run.inst_short * defl[:, i]).sum(1)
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
    parts = [f"<h3 class='esp-h'>{esc(title)}</h3>"]
    if tag:
        parts.append(f"<div class='esp-tag'>{ICON_INFO}<span>{esc(tag)}</span></div>")
    if lead:
        parts.append(f"<p class='esp-lead'>{lead}</p>")
    show("".join(parts))


def kpi(label: str, value: str, sub: str = "", cls: str = "") -> str:
    return (f"<div class='esp-kpi {cls}'><div class='l'>{esc(label)}</div><div class='v'>{value}</div>"
            f"<div class='s'>{sub}</div></div>")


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
                      font=dict(family=FONT, size=12, color=INK), hovermode="x unified", dragmode=False,
                      hoverlabel=dict(bgcolor="white", bordercolor=LINE, font=dict(family=FONT, size=12, color=INK)))
    fig.update_xaxes(showgrid=False, linecolor="#D4D4CE", ticks="outside", tickcolor="#D4D4CE", ticklen=4,
                     tickfont=dict(color=MUTED), fixedrange=True, hoverformat="%b %Y", automargin=True)
    fig.update_yaxes(gridcolor="#EEEEEA", zeroline=False, tickfont=dict(color=MUTED), fixedrange=True, automargin=True,
                     title=dict(text=y_title, font=dict(color=MUTED, size=12)), tickformat=y_format, range=y_range)
    return fig


def plot(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, key=key)


# ---------------------------------------------------------------------------------------------
# Page style
CSS = """
<style>
:root{--esp-b:#66762A;--esp-ink:#1C1C1A;--esp-mut:#6B6B66;--esp-line:#E4E4DF;--esp-soft:#F4F4F0}
[data-testid="stMainBlockContainer"]{max-width:1180px;padding-top:2.6rem;padding-bottom:3.5rem}
@media (max-width:640px){[data-testid="stMainBlockContainer"]{padding-left:1rem;padding-right:1rem;padding-top:1.6rem}}
[data-testid="stSidebarUserContent"]{padding-top:1.4rem}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p{font-size:.84rem;font-weight:600;color:#3F3F3A}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,[data-testid="stSidebar"] .stRadio p{font-size:.84rem}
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
.st-key-child_panels details>summary:hover::after{color:var(--esp-b)}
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
.stTabs [data-baseweb="tab-list"]{gap:6px}
.stTabs [data-baseweb="tab"] p{font-size:.95rem;font-weight:650}
.esp{color:var(--esp-ink);font-variant-numeric:tabular-nums;line-height:1.5}
.esp p{margin:0}
.esp-eyebrow{font-size:.78rem;font-weight:600;color:var(--esp-mut);letter-spacing:.02em;margin-bottom:.6rem}
.esp-title{font-size:2.2rem;line-height:1.12;font-weight:800;letter-spacing:-.03em;margin:0 0 .6rem;color:var(--esp-ink);padding:0}
.esp-sub{font-size:1.02rem;color:#3F3F3A;max-width:44rem}
.esp-hint{font-size:.84rem;color:var(--esp-mut);margin-top:.55rem !important}
.esp-hint .mob{display:none}
@media (max-width:640px){.esp-title{font-size:1.7rem}.esp-hint .desk{display:none}.esp-hint .mob{display:inline}}
.esp-h{font-size:1.18rem;font-weight:750;letter-spacing:-.015em;margin:1.5rem 0 .3rem;color:var(--esp-ink);padding:0;line-height:1.3}
.esp-lead{font-size:.92rem;color:#55554F;max-width:52rem}
.esp-tag{display:flex;align-items:center;gap:7px;font-size:.8rem;font-weight:650;color:#3F3F3A;margin:.15rem 0 .45rem}
.esp-banner{display:flex;gap:10px;align-items:flex-start;background:var(--esp-soft);border-radius:14px;padding:12px 16px;font-size:.9rem;color:#3F3F3A}
.esp-banner .esp-i{margin-top:2px}
.esp-phase .track{position:relative;height:14px}
.esp-phase .bar{position:absolute;left:0;right:0;top:3px;height:8px;border-radius:999px;overflow:hidden;display:flex;background:#E4E4DF}
.esp-phase .hist{background:var(--esp-b)}
.esp-phase .sim{background:#D6DCB4}
.esp-phase .tick{position:absolute;top:0;width:3px;height:14px;margin-left:-1.5px;background:var(--esp-ink);border-radius:2px}
.esp-phase .lg{display:flex;flex-wrap:wrap;gap:4px 18px;margin-top:8px;font-size:.8rem;color:#55554F}
.esp-phase .lg i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.esp-phase .lg i.tk{width:3px;height:11px;border-radius:2px;background:var(--esp-ink)}
.esp-phase .note{font-size:.9rem;color:#3F3F3A;margin-bottom:8px}
.esp-strip{display:flex;flex-wrap:wrap;align-items:center;gap:6px 24px;border:1px solid var(--esp-line);border-radius:12px;padding:9px 16px}
.esp-strip .it{display:flex;align-items:baseline;gap:8px;flex-wrap:wrap}
.esp-strip .k{color:var(--esp-mut);font-size:.78rem;font-weight:600}
.esp-strip .v{font-weight:750;font-size:.95rem}
.esp-strip .asof{margin-left:auto;color:var(--esp-mut);font-size:.78rem}
@media (max-width:640px){.esp-strip .asof{margin-left:0;width:100%}}
.esp-cap{font-size:.78rem;color:var(--esp-mut);margin-top:.4rem !important;max-width:52rem}
.esp-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:12px}
.esp-kpi{background:var(--esp-soft);border-radius:18px;padding:16px 18px 18px;min-width:0}
.esp-kpi .l{font-size:.8rem;font-weight:650;color:#55554F}
.esp-kpi .v{font-size:1.9rem;font-weight:800;letter-spacing:-.03em;line-height:1.15;margin-top:8px;white-space:nowrap}
.esp-kpi .v .cur{font-size:1rem;font-weight:700;color:#55554F;margin-right:5px;letter-spacing:0}
.esp-kpi .v .u{font-size:.95rem;font-weight:650;color:var(--esp-mut);margin-left:5px;letter-spacing:0}
.esp-kpi .s{font-size:.8rem;color:#55554F;margin-top:7px;line-height:1.45}
.esp-kpi.msg{background:#F1F3E4}
.esp-kpi.msg .v{color:var(--esp-b);font-size:1.28rem;white-space:normal;letter-spacing:-.015em;line-height:1.25}
@media (max-width:640px){.esp-kpi .v{font-size:1.65rem}}
.esp-pay{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.esp-pay .c{border:1px solid var(--esp-line);border-radius:16px;padding:14px 16px;min-width:0}
.esp-pay .top{display:flex;align-items:center;gap:10px}
.esp-pay .when{font-weight:750}
.esp-pay .nth{color:var(--esp-mut);font-size:.78rem;margin-left:auto}
.esp-pay .amt{font-size:1.35rem;font-weight:800;letter-spacing:-.02em;margin-top:10px}
.esp-pay .amt .cur{font-size:.85rem;font-weight:700;color:#55554F;margin-right:4px;letter-spacing:0}
.esp-pay .s{font-size:.8rem;color:#55554F;margin-top:3px;line-height:1.45}
.esp-mark{flex:none;position:relative;display:inline-block;width:24px;height:24px;border-radius:50%}
.esp-mark.ok{background:#E7F6EC}.esp-mark.ko{background:#FDECEC}.esp-mark.sim{background:#F2F2EE}
.esp-mark.ok::after{content:"";position:absolute;left:8.5px;top:5px;width:5px;height:10px;border:solid #16A34A;border-width:0 2.2px 2.2px 0;transform:rotate(45deg)}
.esp-mark.ko::before,.esp-mark.ko::after{content:"";position:absolute;left:6px;top:11px;width:12px;height:2.2px;border-radius:2px;background:#DC2626;transform:rotate(45deg)}
.esp-mark.ko::after{transform:rotate(-45deg)}
.esp-mark.sim::after{content:"";position:absolute;left:6px;top:6px;width:12px;height:12px;border-radius:50%;border:1.6px dashed #A3A39B;box-sizing:border-box}
.esp-i{flex:none;display:inline-flex;align-items:center;justify-content:center;width:16px;height:16px;border-radius:50%;border:1.4px solid #6B6B66;color:#6B6B66;font-size:10px;font-weight:800;line-height:1;box-sizing:border-box}
.esp-log{max-height:360px;overflow-y:auto;border:1px solid var(--esp-line);border-radius:16px;padding:2px 16px}
.esp-log .r{display:grid;grid-template-columns:72px 1fr;gap:14px;padding:11px 0;border-bottom:1px solid #F0F0EC;font-size:.88rem}
.esp-log .r:last-child{border-bottom:0}
.esp-log .d{font-weight:750;white-space:nowrap}
.esp-log .g .lb{font-weight:700}
.esp-log .m{color:var(--esp-mut);font-size:.84rem;margin-top:2px}
.esp-log .r.pl .d{color:var(--esp-mut)}
@media (max-width:640px){.esp-log .r{grid-template-columns:1fr;gap:2px}}
.esp-legend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:.8rem;color:#3F3F3A;margin-top:.4rem}
.esp-legend span{display:inline-flex;align-items:center;gap:7px}
.esp-legend .ln{display:inline-block;width:20px;height:0}
.esp-legend .ar{display:inline-block;width:11px;height:11px;border-radius:3px}
.esp-legend .ar.st{border:1px solid #C2CB8E;background:repeating-linear-gradient(135deg,#66762A 0 1.5px,#fff 1.5px 4px)}
.esp-tw{overflow-x:auto;-webkit-overflow-scrolling:touch;margin-top:.3rem}
.esp-t{width:100%;border-collapse:collapse;font-size:.88rem;font-variant-numeric:tabular-nums}
.esp-t th{font-weight:650;font-size:.75rem;line-height:1.25;color:var(--esp-mut);text-align:right;padding:8px 8px;border-bottom:1px solid var(--esp-line);vertical-align:bottom;min-width:62px}
.esp-t td{padding:10px 8px;text-align:right;border-bottom:1px solid #F0F0EC;white-space:nowrap}
.esp-t td:first-child{white-space:normal;min-width:150px;line-height:1.35}
.esp-swipe{display:none;font-size:.75rem;color:var(--esp-mut);margin-top:.3rem !important}
@media (max-width:640px){.esp-t{font-size:.82rem}.esp-t th{padding:7px 6px;min-width:56px}.esp-t td{padding:9px 6px}
.esp-t td:first-child{min-width:112px}.esp-swipe{display:block}}
.esp-t th:first-child,.esp-t td:first-child{text-align:left;padding-left:0}
.esp-t tr:last-child td{border-bottom:0}
.esp-t tr.hl td{font-weight:750}
.esp-t .sw{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:9px;vertical-align:-1px}
.esp-x{font-size:.88rem;color:#3F3F3A;margin-top:.7rem !important;max-width:52rem}
.esp-x b{font-weight:700}
.esp-mix .row{display:flex;align-items:flex-start;gap:10px;padding:9px 0;border-bottom:1px solid #F0F0EC;font-size:.92rem}
.esp-mix .row:last-of-type{border-bottom:0}
.esp-mix .row i{flex:none;display:inline-block;width:11px;height:11px;border-radius:3px;margin-top:5px}
.esp-mix .row .t{color:var(--esp-mut);font-size:.78rem}
.esp-mix .row .p{margin-left:auto;font-weight:750}
.esp-mix .txt{font-size:.86rem;color:#55554F;margin-top:.7rem !important}
.esp-mini{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;margin-top:.2rem}
.esp-mini .c{border:1px solid var(--esp-line);border-radius:14px;padding:12px 14px;min-width:0}
.esp-mini .v{font-size:1.3rem;font-weight:800;letter-spacing:-.02em}
.esp-mini .l{font-size:.8rem;color:#55554F;margin-top:2px;line-height:1.4}
.esp-fam{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:12px}
.esp-foot{border-top:1px solid var(--esp-line);margin-top:2.2rem;padding-top:.4rem}
.esp-cols{max-width:52rem}
.esp-cols ul{margin:.3rem 0 0;padding-left:1.1rem}
.esp-cols li{font-size:.88rem;color:#3F3F3A;margin:.3rem 0;line-height:1.5}
.esp dl.esp-dl{margin:.3rem 0 0 !important;padding:0 !important}
.esp-dl div{display:grid;grid-template-columns:170px 1fr;gap:12px;padding:8px 0;border-bottom:1px solid #F0F0EC;font-size:.88rem}
.esp-dl div:last-child{border-bottom:0}
.esp-dl dt{font-weight:700;margin:0}
.esp-dl dd{margin:0;color:#3F3F3A}
@media (max-width:640px){.esp-dl div{grid-template-columns:1fr;gap:2px}}
.esp-links{font-size:.86rem;color:var(--esp-mut);margin-top:1.4rem !important;line-height:1.8}
.esp-links a{color:var(--esp-b);text-decoration:none;font-weight:650;overflow-wrap:anywhere}
.esp-ok{display:flex;align-items:center;gap:8px;font-weight:700;font-size:.92rem}
.esp-ok.bad{color:#991B1B}
.esp-code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.82rem}
</style>
"""


# ---------------------------------------------------------------------------------------------
# Sidebar: the inputs
def child_panel_label(i: int, frequency: str) -> str:
    """The header of a child's panel: 'Child 1' and, in italics (set smaller and muted by the CSS), the age and
    the contribution now entered. The values are read from the widgets' session state, so the header always
    matches the inputs inside the panel."""
    age = st.session_state.get(f"age_{i}", DEFAULT_AGES[i])
    contribution = st.session_state.get(f"contrib_{i}", DEFAULT_CONTRIBUTION)
    return f"Child {i + 1} *age {int(age)} · {eur(contribution)}/{per(frequency)}*"


def sidebar() -> dict:
    with st.sidebar:
        show("<div style='font-size:1.15rem;font-weight:800;letter-spacing:-.02em'>Your plan</div>"
             "<p style='font-size:.84rem;color:#6B6B66;margin-top:.15rem'>Results update as soon as you change a value.</p>")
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
        n = int(st.number_input("Number of children", min_value=1, max_value=4, value=2, step=1, key="n_children"))
        children = []
        panels = st.container(key="child_panels", gap=None)
        for i in range(n):
            name = f"Child {i + 1}"
            # One panel per child, closed at first. The key keeps a panel open while its header changes.
            with panels.expander(child_panel_label(i, frequency), key=f"child_panel_{i}"):
                left, right = st.columns(2)
                age = int(left.number_input("Age in start year", min_value=0, max_value=20, value=DEFAULT_AGES[i],
                                            step=1, key=f"age_{i}", help="The age the child reaches during the start year."))
                uni = int(right.number_input("University age", min_value=17, max_value=20, value=DEFAULT_UNI_AGE, step=1,
                                             key=f"uni_{i}", help="The age at which the first instalment is due "
                                                                  "(end of September of that year)."))
                goal = float(st.number_input(
                    f"Total goal (EUR, in {start_year} euros)", min_value=1_000, max_value=1_000_000, value=DEFAULT_GOAL,
                    step=1_000, key=f"goal_{i}",
                    help="The full cost of the three years of university, in euros of the start year. It is paid in "
                         "three equal instalments that grow with euro-area inflation."))
                contribution = float(st.number_input(
                    f"Contribution per {per(frequency)} (EUR)", min_value=10, max_value=100_000,
                    value=DEFAULT_CONTRIBUTION, step=10, key=f"contrib_{i}",
                    help="A fixed amount, paid from the start until the month before the first instalment."))
                error = None
                if age > uni:
                    error = (f"{name}: the age in {start_year} ({age}) is above the university age ({uni}). "
                             "Lower the age or raise the university age.")
                    st.error(error)
            children.append({"name": name, "age": age, "uni_age": uni, "goal": goal, "contribution": contribution,
                             "error": error})
        show("<p style='font-size:.78rem;color:#6B6B66;margin-top:1rem;line-height:1.5'>Fixed for every plan: "
             f"trading costs of {engine.TC:.2%} of each amount bought or sold; full rebalancing every January; three "
             "instalments at the end of September of the years the child turns U, U+1 and U+2.</p>")
    return {"start_year": int(start_year), "frequency": frequency, "profile": profile, "children": children}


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
        lg = f"<span><i style='background:#66762A'></i>Real market data · {mon(plan.dates[1])} to {mon(plan.dates[-1])} · {T} months</span>"
    else:
        h = 100.0 * nh / T
        note = (f"Real market data up to {mon(v['end'])}; after that, {v['mc']['n_paths']:,} hypothetical scenarios. "
                "Results that depend on the scenarios are marked as such: they are not forecasts.")
        bar = f"<div class='hist' style='width:{h:.3f}%'></div><div class='sim' style='width:{100 - h:.3f}%'></div>"
        lg = (f"<span><i style='background:#66762A'></i>Real market data · {mon(plan.dates[1])} to {mon(v['end'])} · {nh} months</span>"
              f"<span><i style='background:#D6DCB4'></i>Hypothetical scenarios · {mon(plan.dates[nh + 1])} to "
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
    sy, t1 = v["start_year"], plan.t(1)
    unit = f"/ {per(freq)}"
    start = f"Jan {sy}"
    cards = []
    if v["complete"]:
        s = v["table"].loc["Strategy"]
        n_full = int(s["n_full"])
        cards.append(kpi("Wealth at the first instalment", big_eur(s["wealth_t1"]),
                         f"{mon(t1)}, just before the first payment · {eur(s['wealth_t1_real'])} in {sy} euros"))
        paid_dates = ", ".join(mon(plan.t(j)) for j in (1, 2)) + f" and {mon(plan.t(3))}"
        cards.append(kpi("Instalments paid in full", f"{n_full}<span class='u'>of 3</span>",
                         paid_dates if n_full == 3 else f"{3 - n_full} of the three not paid in full"))
        cstar = v["cstar"]["exact"]
        cards.append(kpi("Contribution needed", big_eur(cstar, unit),
                         f"The constant amount from {start} that pays the three instalments exactly. "
                         f"This plan pays {eur(c['contribution'])} a {per(freq)}."))
        if n_full == 3:
            title = "Goal reached"
            text = f"All three instalments were paid in full, with {eur(s['surplus'])} left over after the last one."
        else:
            title = "Goal not reached"
            text = (f"{n_full} of 3 instalments were paid in full; {eur(s['shortfall'])} was missing in total. "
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
        past = [j for j in (1, 2, 3) if plan.t(j) <= end]
        short_past = [j for j in past if v["hist"] is not None
                      and v["hist"].runs["Strategy"].inst_short[0, j - 1] >= 1e-6]
        sub = f"Share of the {m['n_paths']:,} hypothetical scenarios that pay all three instalments in full"
        if past:
            sub = (f"{len(past) - len(short_past)} of {len(past)} instalment{'s' if len(past) > 1 else ''} already "
                   f"paid in full. " + sub)
        cards.append(kpi("Chance of paying all three", prob(ms["p_full"]), sub))
        c50, c80 = v["cstar"]["p50"], v["cstar"]["p80"]
        cards.append(kpi("Contribution needed", big_eur(c80, unit),
                         f"The constant amount from {start} that pays all three instalments in 80% of the scenarios "
                         f"(median scenario: {eur(c50)}). This plan pays {eur(c['contribution'])} a {per(freq)}."))
        p = ms["p_full"]
        instead = f"Paying {eur(c80)} a {per(freq)} from {start} instead would have done so in 80% of them."
        if short_past:
            title = "Goal not reached"
            text = (f"The {mon(plan.t(short_past[0]))} instalment could not be paid in full. "
                    f"Paying {eur(c80)} a {per(freq)} from {start} would have paid all three in 80% of the scenarios.")
        elif p >= 0.8:
            title = "Likely to reach the goal"
            text = f"{prob(p)} of the hypothetical scenarios pay all three instalments in full."
        elif p >= 0.5:
            title = "The goal is uncertain"
            text = f"Only {prob(p)} of the scenarios pay all three instalments in full. {instead}"
        elif p > 0:
            title = "The goal is at risk"
            text = f"Only {prob(p)} of the scenarios pay all three instalments in full. {instead}"
        else:
            title = "The goal is out of reach"
            text = f"None of the scenarios pays all three instalments in full. {instead}"
        cards.append(kpi("Will the goal be reached?", esc(title), esc(text) + " Scenarios, not forecasts.", cls="msg"))
    show(f"<div class='esp-kpis'>{''.join(cards)}</div>")


def render_payouts(v: dict, c: dict) -> None:
    plan, m, sy = v["plan"], v["mc"], v["start_year"]
    section("Payout schedule",
            f"Three instalments at the end of September of the years the child turns {c['uni_age']}, "
            f"{c['uni_age'] + 1} and {c['uni_age'] + 2}. Each is a third of the goal, raised with euro-area inflation "
            "(the latest published month of the HICP).")
    cards = []
    for j in (1, 2, 3):
        t = plan.t(j)
        nth = ("First", "Second", "Third")[j - 1] + " instalment"
        if t <= v["end"]:
            run = v["hist"].runs["Strategy"]
            due, paid, short = run.inst_due[0, j - 1], run.inst_paid[0, j - 1], run.inst_short[0, j - 1]
            ok = short < 1e-6
            mark = MARK_OK if ok else MARK_KO
            sub = "Paid in full" if ok else f"Paid {eur(paid)}; {eur(short)} short"
            amount = big_eur(due)
        else:
            mark = MARK_SIM
            amount = big_eur(plan.goal / 3.0)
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
    section("Allocation changes",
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
        fig.add_trace(go.Scatter(x=x, y=idx, mode="lines", name=engine.PORTFOLIOS[key],
                                 line=dict(color=COLORS[key], width=2.8 if key == "Strategy" else 1.6, dash=DASH[key]),
                                 hovertemplate="%{y:.3f}"))
    for j in (1, 2, 3):
        if v["plan"].t(j) <= d[-1]:
            fig.add_vline(x=v["plan"].t(j), line=dict(color="#C9C9C2", width=1, dash="dot"))
    return style_figure(fig, y_title="Value of 1 euro", y_format=".2f")


def render_growth(v: dict) -> None:
    hist = v["hist"]
    if hist is None:
        return
    so_far = "" if v["complete"] else f" So far: {mon(hist.plan.dates[1])} to {mon(v['end'])}."
    section("Growth of the portfolio",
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
                           marker=dict(colors=[ASSET_COLORS[a] for a in engine.ASSETS], line=dict(color="white", width=2)),
                           hovertemplate="%{label}: %{value:.1f}%<extra></extra>"))
    fig.add_annotation(text=f"<b>{100 * w[0]:.0f}%</b><br><span style='font-size:12px;color:{MUTED}'>equity</span>",
                       showarrow=False, font=dict(family=FONT, size=24, color=INK), x=0.5, y=0.5)
    fig.update_layout(height=230, margin=dict(l=8, r=8, t=8, b=8), showlegend=False, paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT), hoverlabel=dict(bgcolor="white", font=dict(family=FONT, color=INK)))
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
    section("Investment mix", esc(when) + ".")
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
        items.append(("Planned", OLIVE, "stripes"))
    items += [("Target: equity", INK, "dash"), ("Target: equity + bonds", INK, "dot")]
    legend(items)
    plot(fig_weights(v), key=f"weights_{v['name']}")


def fig_fan(v: dict) -> go.Figure:
    plan, m = v["plan"], v["mc"]
    d, fan = plan.dates, m["fan"]
    k0 = 0 if v["complete"] else v["n_hist"]
    x = d[k0:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=fan[2, k0:], mode="lines", line=dict(width=0, color=OLIVE), name="90th percentile",
                             hovertemplate="EUR %{y:,.0f}"))
    fig.add_trace(go.Scatter(x=x, y=fan[0, k0:], mode="lines", line=dict(width=0, color=OLIVE), fill="tonexty",
                             fillcolor=rgba(OLIVE, 0.14), name="10th percentile", hovertemplate="EUR %{y:,.0f}"))
    fig.add_trace(go.Scatter(x=x, y=fan[1, k0:], mode="lines", line=dict(color=OLIVE, width=2.4), name="Median scenario",
                             hovertemplate="EUR %{y:,.0f}"))
    if v["complete"]:
        hist = v["hist"]
        actual = hist.runs["Strategy"].V[0] * hist.hicp_lag[0] / hist.hicp_lag
        fig.add_trace(go.Scatter(x=hist.plan.dates, y=actual, mode="lines", line=dict(color=INK, width=2),
                                 name="What really happened", hovertemplate="EUR %{y:,.0f}"))
    else:
        fig.add_trace(go.Scatter(x=d[:k0 + 1], y=fan[1, :k0 + 1], mode="lines", line=dict(color=INK, width=2),
                                 name="Real data", hovertemplate="EUR %{y:,.0f}"))
        fig.add_vline(x=v["end"], line=dict(color=INK, width=1))
    fig.add_hline(y=plan.goal, line=dict(color="#A3A39B", width=1, dash="dot"))
    return style_figure(fig, height=340, y_title=f"EUR, in {v['start_year']} euros", y_format=",.0f")


def render_mc(v: dict, data: engine.MarketData) -> None:
    m, plan, sy = v["mc"], v["plan"], v["start_year"]
    ms, n = m["summary"], m["n_paths"]
    method = (f"{n:,} hypothetical market paths built from the {mon(engine.START)} to {mon(engine.END)} monthly returns, "
              f"reshuffled in blocks that last {engine.MC_MEAN_BLOCK} months on average (a stationary block bootstrap, "
              f"fixed seed {engine.MC_SEED}). Each path keeps the months of equity, bonds, cash, inflation and interest "
              "rates together.")
    if v["complete"]:
        section("What else could have happened",
                f"The same plan re-run from {mon(plan.dates[1])} on {method} The dark line is what really happened.",
                tag="Hypothetical scenarios, not forecasts")
        legend([("What really happened", INK, "solid"), ("Median scenario", OLIVE, "solid"),
                ("10% to 90% of scenarios", rgba(OLIVE, 0.25), "area"), (f"Goal, in {sy} euros", "#A3A39B", "dot")])
    else:
        section("What could happen next",
                f"From {mon(plan.dates[v['n_hist'] + 1])} the plan continues on {method} Up to {mon(v['end'])} every "
                "path follows real history.", tag="Hypothetical scenarios, not forecasts")
        legend([("Real data", INK, "solid"), ("Median scenario", OLIVE, "solid"),
                ("10% to 90% of scenarios", rgba(OLIVE, 0.25), "area"), (f"Goal, in {sy} euros", "#A3A39B", "dot")])
    plot(fig_fan(v), key=f"fan_{v['name']}")
    show(f"<p class='esp-cap'>Wealth in {sy} euros, the same units as the goal: each amount is deflated with "
         "euro-area inflation along its own path.</p>")
    cells = [f"<div class='c'><div class='v'>{prob(ms['p_full'])}</div><div class='l'>of the scenarios pay all three "
             "instalments in full</div></div>"]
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
                  "contribution to third instalment.")
    else:
        window = (f"Real data so far: {mon(hist.plan.dates[1])} to {mon(v['end'])} ({months} months), the part of the "
                  "plan that has already happened.")
        if months < 36:
            window += " With so few months these statistics say little."
    section("Statistics", esc(window))

    def row(k, cells):
        return {"name": engine.PORTFOLIOS[k], "color": COLORS[k], "cells": cells, "strong": k == "Strategy"}

    # Return
    if v["complete"]:
        cols = ["Portfolio", "Average return", "Compound return", "After inflation", "Wealth at 1st instalment (EUR)",
                "Left over at the end (EUR)"]
        body = [row(k, [pct(r["ann_mean"]), pct(r["cagr"]), pct(r["cagr_real"]), money(r["wealth_t1"]), money(r["net"])])
                for k, r in rows.items()]
        tail = ("Wealth at the first instalment is what the account held just before the first payment; left over is "
                "what remained after the third (a minus sign means the instalments could not all be paid).")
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
    dash = "<span style='color:#A3A39B'>—</span>"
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


def render_child(v: dict, c: dict, inputs: dict, data: engine.MarketData) -> None:
    if c["age"] == c["uni_age"]:
        st.warning(f"University starts in {v['start_year']}, the start year: there are only nine months of saving "
                   "before the first instalment.")
    render_phase(v)
    render_status(v)
    render_kpis(v, c, inputs)
    render_payouts(v, c)
    render_log(v)
    render_growth(v)
    render_mix(v, inputs)
    render_mc(v, data)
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
    cards = [kpi("Total contributions", big_eur(tot["contributions"]), "Everything paid in, all children together"),
             kpi("Wealth at the first instalments", big_eur(tot["wealth_t1"]),
                 "Each child's portfolio just before their first payment, added up"),
             kpi("Instalments due", big_eur(tot["due"]), f"{3 * len(views)} instalments in total, raised with inflation"),
             kpi("Left over or short", big_eur(tot["net"]), "After every child's last instalment; a minus sign means short")]
    show(f"<div class='esp-fam'>{''.join(cards)}</div>")
    cols = ["Child", "Contributions (EUR)", "Wealth at 1st instalment (EUR)", "Instalments due (EUR)",
            "Left over or short (EUR)", "All three paid"]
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
    fig.add_hline(y=100, line=dict(color="#C9C9C2", width=1, dash="dot"))
    return style_figure(fig, height=330, y_title="Value of 100 invested", y_format=",.0f")


def render_prices(data: engine.MarketData) -> None:
    stats = asset_table(data, data.fingerprint())
    eq, bd = stats.loc[engine.TICKERS["equity"]], stats.loc[engine.TICKERS["bonds"]]
    section(f"How the three ETFs moved, {mon(data.dates[0])} to {mon(data.dates[-1])}",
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
    rows = []
    for name, v in views.items():
        plan, c, m = v["plan"], by_name[name], v["mc"]
        row = {"child": name, "start_year": v["start_year"], "age_in_start_year": c["age"], "university_age": c["uni_age"],
               "goal_eur_start_year": c["goal"], "contribution_eur": c["contribution"], "frequency": inputs["frequency"],
               "risk_level": inputs["profile"], "first_instalment": f"{plan.t(1):%Y-%m-%d}",
               "last_instalment": f"{plan.t(3):%Y-%m-%d}",
               "results": "historical" if v["complete"] else f"historical to {v['end']:%Y-%m}, then Monte Carlo",
               "months_historical": v["n_hist"], "months_simulated": plan.T - v["n_hist"],
               "contributions_total_eur": float(plan.contrib.sum())}
        if v["table"] is not None:
            s = v["table"].loc["Strategy"]
            for k in ("ann_mean", "cagr", "cagr_real", "vol", "max_dd", "sharpe", "alpha", "alpha_t", "beta", "ir"):
                row[f"strategy_{k}"] = float(s[k])
            row["b1_cagr"] = float(v["table"].loc["B1", "cagr"])
        if v["complete"]:
            s = v["table"].loc["Strategy"]
            row.update({"wealth_first_instalment_eur": float(s["wealth_t1"]),
                        "wealth_first_instalment_eur_start_year": float(s["wealth_t1_real"]),
                        "instalments_paid_in_full": int(s["n_full"]), "shortfall_eur": float(s["shortfall"]),
                        "surplus_eur": float(s["surplus"]), "net_eur_start_year": float(s["net_real"]),
                        "irr": float(s["irr"]), "contribution_needed_exact_eur": v["cstar"]["exact"],
                        "mc_from_start_p_full": m["p_full"], "mc_from_start_wealth_percentile": m["w1_pct"],
                        "mc_from_start_net_percentile": m["net_pct"]})
        else:
            ms = m["summary"]
            row.update({"mc_p_full": ms["p_full"], "mc_p_short": ms["p_short"],
                        "mc_expected_shortfall_eur_start_year": ms["exp_short_real"],
                        "mc_wealth_first_instalment_p10_eur_start_year": ms["w1_real_p10"],
                        "mc_wealth_first_instalment_p50_eur_start_year": ms["w1_real_p50"],
                        "mc_wealth_first_instalment_p90_eur_start_year": ms["w1_real_p90"],
                        "contribution_needed_p50_eur": v["cstar"]["p50"], "contribution_needed_p80_eur": v["cstar"]["p80"]})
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
                    "notebook</div><ul style='font-size:.85rem;color:#3F3F3A'>" +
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
        "<b>Three ETFs:</b> IWDA (shares of developed countries worldwide), SXRP (euro-area government bonds, 3 to 7 "
        "years) and XEON (a fund that earns the euro overnight interest rate, close to cash). All three reinvest their "
        "income.",
        f"<b>Glide path.</b> The share in equity stays at the profile's starting level until 10 years before the first "
        f"instalment, then falls in a straight line ({profiles}). In the last 3 years the rest moves from bonds into "
        "cash, and the final mix is held while the instalments are paid.",
        "<b>Rebalancing.</b> Once a year, at the end of January, the portfolio is brought back to the target for the time "
        "left. In between, new contributions are invested at the target mix.",
        f"<b>Costs.</b> {engine.TC:.2%} of every amount bought or sold. The funds' own yearly fees are already in their "
        "prices.",
        "<b>Instalments.</b> Three, at the end of September of the years the child turns U, U+1 and U+2. Each is a third "
        "of the goal, raised with euro-area inflation (HICP, latest published month).",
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
        ("Contribution needed", "The constant amount, paid from the start of the plan, that pays the three instalments: "
                                "exactly, when the whole plan is in the past; otherwise in 80% of the scenarios, with "
                                "the median scenario beside it."),
        ("Chance of paying all three", "The share of the Monte Carlo scenarios in which all three instalments are paid "
                                       "in full."),
        ("Time-weighted returns", "All the statistics use returns that leave out the effect of contributions and "
                                  "instalments, so they measure the investments, not the timing of the cash flows."),
    ]
    limits = [
        "No taxes are included.",
        "Past performance does not guarantee future results.",
        "Monte Carlo results are scenarios, not predictions. They reshuffle the months of 2010 to 2026, a period of low "
        "interest rates and strong share markets, so they may be optimistic, and they ignore events that did not "
        "happen in those years.",
        "Trades are assumed at month-end closing prices, with a flat cost of 0.10%.",
        "The savings-account rate after September 2026 repeats the September 2026 value.",
        "This is a course project, not investment advice.",
    ]
    show("<div class='esp-foot'></div>")
    section("How the strategy works")
    show("<div class='esp-cols'><ul>" + "".join(f"<li>{x}</li>" for x in how) + "</ul></div>")
    section("What the numbers mean")
    show("<dl class='esp-dl'>" + "".join(f"<div><dt>{esc(k)}</dt><dd>{esc(d)}</dd></div>" for k, d in stats) + "</dl>")
    section("Limitations")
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
    views, errors = {}, {}
    with st.spinner(f"Running {engine.MC_PATHS:,} scenarios for each child..."):
        for c in inputs["children"]:
            if c["error"]:
                errors[c["name"]] = c["error"]
                continue
            try:
                views[c["name"]] = child_view(data, fp, inputs["start_year"], c["name"], c["age"], c["uni_age"],
                                              c["goal"], c["contribution"], inputs["frequency"], inputs["profile"])
            except ValueError as exc:
                errors[c["name"]] = f"{c['name']}: {exc}"
            except Exception as exc:  # never show a traceback to a parent
                errors[c["name"]] = f"{c['name']}: this plan could not be computed ({type(exc).__name__}: {exc})."
    tabs = st.tabs([c["name"] for c in inputs["children"]] + ["Family"])
    for tab, c in zip(tabs, inputs["children"]):
        with tab:
            if c["name"] in errors:
                st.error(errors[c["name"]])
                continue
            render_child(views[c["name"]], c, inputs, data)
    with tabs[-1]:
        render_family(views, errors)
    render_prices(data)
    render_footer(data)
    render_downloads(views, inputs, data)
    render_repro(data, expected)
    render_links(data)


if __name__ == "__main__":
    main()
