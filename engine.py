# ==== NOTEBOOK SECTION 2: DATA ====
"""engine.py - Education Savings Portfolio for Parents (2270 Financial Modeling, group AH).

One pure-Python module holds all the logic: data, glide path, contributions, rebalancing,
payouts, allocation-change log, costs, performance metrics, Monte Carlo and tests.
The notebook writes this file with %%writefile and the Streamlit app imports the identical
file, so both always produce the same numbers. It never imports Streamlit.
"""
from __future__ import annotations

import dataclasses
import hashlib
import io
import pathlib
import time

import numpy as np
import pandas as pd
import requests

ENGINE_VERSION = "1.1.0"

# Sample period, set explicitly as the brief requires.
START = "2010-01-01"   # first monthly return: January 2010 (first price: 31 Dec 2009)
END = "2026-10-31"     # last monthly return: October 2026

TICKERS = {"equity": "IWDA.AS", "bonds": "SXRP.DE", "cash": "XEON.DE"}
ASSETS = ("equity", "bonds", "cash")
RET_COLS = ["r_equity", "r_bonds", "r_cash"]
ETF_NAMES = {
    "equity": "iShares Core MSCI World UCITS ETF (Acc)",
    "bonds": "iShares EUR Govt Bond 3-7yr UCITS ETF (Acc)",
    "cash": "Xtrackers II EUR Overnight Rate Swap UCITS ETF 1C",
}

ECB_API = "https://data-api.ecb.europa.eu/service/data"
ECB_KEYS = {
    "hicp": "HICP/M.U2.N.000000.4D0.INX",         # euro-area HICP, all items, index 2025 = 100
    "eonia": "EON/D.EONIA_TO.RATE",                # EONIA, daily, % per year
    "estr": "EST/B.EU000A2X2A25.WT",               # euro short-term rate (EUR STR), daily, % per year
    "savings": "MIR/M.U2.B.L23.D.R.A.2250.EUR.N",  # household deposits redeemable at notice <= 3 months, % per year
}
ESTR_FROM = "2019-10-01"   # EONIA up to 30 Sep 2019, EUR STR from 1 Oct 2019
SAVINGS_LAST = "2026-09"   # last savings-rate month used; October 2026 repeats it (fixed for reproducibility)


def _month_end_alias() -> str:
    """'ME' on pandas >= 2.2, 'M' on older versions."""
    try:
        pd.date_range("2000-01-31", periods=2, freq="ME")
        return "ME"
    except (ValueError, KeyError):
        return "M"


ME = _month_end_alias()
MONTH = pd.offsets.MonthEnd(1)


def month_end(ts) -> pd.Timestamp:
    """The month-end on or after a date."""
    return pd.Timestamp(ts) + pd.offsets.MonthEnd(0)


def _mnum(ts) -> int:
    ts = pd.Timestamp(ts)
    return ts.year * 12 + ts.month - 1


def _from_mnum(m: int) -> pd.Timestamp:
    return month_end(pd.Timestamp(year=int(m) // 12, month=int(m) % 12 + 1, day=1))


def _retry(fn, tries: int = 4, wait: float = 3.0):
    last = None
    for attempt in range(tries):
        try:
            return fn()
        except Exception as exc:  # network errors and rate limits
            last = exc
            time.sleep(wait * (attempt + 1))
    raise RuntimeError(f"download failed after {tries} attempts: {last}")


def ecb_series(key: str, start: str | None = None, end: str | None = None) -> pd.Series:
    """One ECB Data Portal series (SDMX REST, CSV). Always pass a full key."""
    flow, series = key.split("/", 1)
    params = {"format": "csvdata", "detail": "dataonly"}
    if start:
        params["startPeriod"] = start
    if end:
        params["endPeriod"] = end

    def get():
        r = requests.get(f"{ECB_API}/{flow}/{series}", params=params, timeout=60)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        if df.empty:
            raise ValueError(f"no observations for {key}")
        values = pd.to_numeric(df["OBS_VALUE"], errors="coerce").to_numpy()
        s = pd.Series(values, index=pd.to_datetime(df["TIME_PERIOD"]), name=key)
        return s.dropna().sort_index()

    return _retry(get)


def load_prices(start: str = START, end: str = END) -> pd.DataFrame:
    """Month-end adjusted closes in EUR (yfinance, auto_adjust=True), from 31 Dec 2009 to END.

    All three ETFs accumulate their income, so the adjusted and raw closes coincide.
    Missing daily values (exchange holidays) carry the last traded price forward.
    """
    import yfinance as yf

    t0 = month_end(start) - MONTH
    tickers = list(TICKERS.values())
    dl_start = (t0 - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    dl_end = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    def get():
        df = yf.download(tickers, start=dl_start, end=dl_end, auto_adjust=True,
                         progress=False, threads=False)
        close = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]]
        close = close.reindex(columns=tickers)
        if close.empty or close.isna().all().any():
            raise ValueError("yfinance returned no prices for at least one ticker")
        return close

    daily = _retry(get)
    idx = pd.to_datetime(daily.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    daily = daily.set_axis(idx).sort_index().ffill()
    monthly = daily.resample(ME).last().loc[t0:month_end(end)]
    monthly.columns = list(TICKERS)
    if monthly.isna().any().any():
        raise ValueError(f"missing month-end prices:\n{monthly[monthly.isna().any(axis=1)]}")
    return monthly


def load_riskfree(start: str = START, end: str = END) -> pd.Series:
    """Monthly risk-free return: EONIA to 30 Sep 2019, EUR STR from 1 Oct 2019.

    Each calendar day earns the latest published overnight rate (ACT/360), compounded daily.
    """
    t0 = month_end(start) - MONTH
    eonia = ecb_series(ECB_KEYS["eonia"], (t0 - pd.Timedelta(days=40)).strftime("%Y-%m-%d"), "2019-09-30")
    estr = ecb_series(ECB_KEYS["estr"], ESTR_FROM, month_end(end).strftime("%Y-%m-%d"))
    daily = pd.concat([eonia.loc[:"2019-09-30"], estr.loc[ESTR_FROM:]])
    days = pd.date_range(daily.index[0], month_end(end), freq="D")
    rate = daily.reindex(days).ffill()
    growth = (1.0 + rate / 100.0 / 360.0).resample(ME).prod() - 1.0
    return growth.loc[t0:month_end(end)]


def load_hicp(start: str = START, end: str = END) -> pd.Series:
    """Euro-area HICP index levels at month-ends, from the month before t0 to END."""
    first = month_end(start) - 2 * MONTH
    s = ecb_series(ECB_KEYS["hicp"], first.strftime("%Y-%m"), month_end(end).strftime("%Y-%m"))
    s.index = s.index + pd.offsets.MonthEnd(0)
    s = s.reindex(pd.date_range(first, month_end(end), freq=ME))
    if s.isna().any():
        raise ValueError(f"HICP missing for {list(s.index[s.isna()].strftime('%Y-%m'))}")
    return s


def load_savings_rate(start: str = START, end: str = END) -> pd.Series:
    """ECB household savings-deposit rate (% per year), carried forward after SAVINGS_LAST."""
    t0 = month_end(start) - MONTH
    s = ecb_series(ECB_KEYS["savings"], t0.strftime("%Y-%m"), SAVINGS_LAST)
    s.index = s.index + pd.offsets.MonthEnd(0)
    return s.reindex(pd.date_range(t0, month_end(end), freq=ME)).ffill()


@dataclasses.dataclass
class MarketData:
    """Monthly data on a month-end grid from t0 (31 Dec 2009) to END.

    Row k holds the month-end prices at date k and the returns from date k-1 to date k.
    hicp is the index of that month; hicp_lag is the index of the previous month, i.e. the
    latest figure published by date k (one-month publication lag).
    """
    monthly: pd.DataFrame
    hicp: pd.Series
    source: str = "live"
    notes: list = dataclasses.field(default_factory=list)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.monthly.index

    @property
    def R(self) -> np.ndarray:
        """(202, 3) monthly returns of equity, bonds and cash, Jan 2010 to Oct 2026."""
        return self.monthly[RET_COLS].to_numpy()[1:]

    def fingerprint(self) -> str:
        return data_fingerprint(self)


def _assemble(prices: pd.DataFrame, rf: pd.Series, sav_rate: pd.Series, hicp: pd.Series,
              start: str = START, end: str = END, source: str = "live") -> MarketData:
    t0 = month_end(start) - MONTH
    idx = pd.date_range(t0, month_end(end), freq=ME)
    m = pd.DataFrame(index=idx)
    for a in ASSETS:
        m[f"p_{a}"] = prices[a].reindex(idx).to_numpy()
    for a in ASSETS:
        p = m[f"p_{a}"]
        m[f"r_{a}"] = p / p.shift(1) - 1.0
    m["rf"] = rf.reindex(idx).to_numpy()
    m["sav_rate"] = sav_rate.reindex(idx).to_numpy()
    m["r_sav"] = (1.0 + m["sav_rate"] / 100.0) ** (1.0 / 12.0) - 1.0
    h = hicp.reindex(pd.date_range(t0 - MONTH, month_end(end), freq=ME))
    m["hicp"] = h.reindex(idx).to_numpy()
    m["hicp_lag"] = h.shift(1).reindex(idx).to_numpy()
    m["infl"] = m["hicp"] / m["hicp_lag"] - 1.0
    body = m.iloc[1:]
    bad = body.columns[body.isna().any()].tolist()
    if bad or np.isnan(m["hicp_lag"].iloc[0]):
        raise ValueError(f"missing monthly values in {bad or ['hicp_lag at t0']}")
    m.index.name = "date"
    return MarketData(monthly=m, hicp=h, source=source)


def load_data(start: str = START, end: str = END, snapshot: str | None = None) -> MarketData:
    """Live data from yfinance and the ECB. If a download fails and a snapshot path is
    given (the app's fallback), the snapshot is used instead and the reason is recorded."""
    try:
        data = _assemble(load_prices(start, end), load_riskfree(start, end),
                         load_savings_rate(start, end), load_hicp(start, end), start, end)
        filled = data.monthly.index[data.monthly.index > pd.Timestamp(SAVINGS_LAST) + pd.offsets.MonthEnd(0)]
        if len(filled):
            data.notes.append(f"Savings rate after {SAVINGS_LAST} repeats the {SAVINGS_LAST} value "
                              f"({', '.join(filled.strftime('%b %Y'))}).")
        return data
    except Exception as exc:
        if snapshot is None or not pathlib.Path(snapshot).exists():
            raise
        data = load_snapshot(snapshot, start, end)
        data.notes.append(f"Live download failed ({type(exc).__name__}); using the data snapshot.")
        return data


SNAPSHOT_COLS = ["p_equity", "p_bonds", "p_cash", "rf", "sav_rate"]


def save_snapshot(data: MarketData, path) -> None:
    """Monthly data to CSV at full precision (the app's fallback; the notebook never reads it)."""
    out = data.monthly[SNAPSHOT_COLS].reindex(data.hicp.index)
    out["hicp"] = data.hicp.to_numpy()
    out.index.name = "date"
    out.to_csv(path, float_format="%.17g")


def load_snapshot(path, start: str = START, end: str = END) -> MarketData:
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    prices = pd.DataFrame({a: df[f"p_{a}"] for a in ASSETS})
    return _assemble(prices, df["rf"], df["sav_rate"], df["hicp"], start, end, source="snapshot")


def data_fingerprint(data: MarketData) -> str:
    """SHA-256 of every monthly input used by the model (11 significant digits)."""
    cols = RET_COLS + ["rf", "r_sav", "hicp", "hicp_lag"]
    m = data.monthly[cols].iloc[1:]
    lines = [",".join([d.strftime("%Y-%m")] + [f"{x:.10e}" for x in row])
             for d, row in zip(m.index, m.to_numpy())]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def engine_hash(path=None) -> str:
    """SHA-256 of this file (line endings and trailing blank lines normalised)."""
    p = pathlib.Path(path or __file__)
    src = p.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip() + "\n"
    return hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]


def asset_stats(data: MarketData) -> pd.DataFrame:
    """Sample statistics of the three ETFs (monthly returns, Jan 2010 to Oct 2026)."""
    rows = {}
    for a, col in zip(ASSETS, RET_COLS):
        r = data.monthly[col].iloc[1:]
        idx = (1.0 + r).cumprod()
        rows[TICKERS[a]] = {
            "cagr": idx.iloc[-1] ** (12.0 / len(r)) - 1.0,
            "vol": r.std(ddof=1) * np.sqrt(12.0),
            "max_dd": float((idx / np.maximum.accumulate(np.r_[1.0, idx.to_numpy()])[1:] - 1.0).min()),
            "worst_month": r.min(),
            "ret_2022": float((1.0 + r.loc["2022"]).prod() - 1.0),
        }
    return pd.DataFrame(rows).T


# ==== NOTEBOOK SECTION 3: STRATEGY ====
PROFILES = {
    "Cautious": {"e_max": 0.60, "e_end": 0.05, "description": "I prefer to avoid big losses, even if I earn less"},
    "Balanced": {"e_max": 0.75, "e_end": 0.10, "description": "I accept some ups and downs for a better result"},
    "Ambitious": {"e_max": 0.90, "e_end": 0.15, "description": "I accept bigger ups and downs for a higher potential gain"},
}
GLIDE_YEARS = 10.0     # equity starts to fall 10 years before the first instalment
CASH_YEARS = 3.0       # bonds move into cash over the last 3 years
TC = 0.001             # transaction cost: 0.10% of traded value, one-way, on every trade
REBALANCE_MONTH = 1    # full rebalancing at the end of January
INSTALMENT_MONTH = 9   # instalments are paid at the end of September
FREQUENCIES = ("monthly", "quarterly", "annual")
B1_WEIGHTS = (0.60, 0.40, 0.00)
RULES = {
    "annual": "Annual rebalancing only (main strategy)",
    "threshold": "Annual + 5 pp drift threshold",
    "contrib_only": "Contributions only (no selling)",
}
# Dynamic glide path (an option, not the main strategy): at a January rebalancing before the first
# instalment, once the funding ratio reaches LOCK_FR the portfolio moves to its end allocation for good.
LOCK_FR = 1.10
RULE_NAMES = {**RULES, "dynamic": "Dynamic glide path (end allocation once the funding ratio reaches the lock-in level)"}
YEARS_OF_STUDY = 3     # annual instalments per child: one per year of study (3 = Italian laurea triennale)


def glide_weights(tau_years, profile: str = "Balanced") -> np.ndarray:
    """Target weights (equity, bonds, cash) for a time tau (years) to the first instalment.

    equity = E_max for tau >= 10, E_end + (E_max - E_end) * tau / 10 for 0 <= tau < 10,
    and E_end from the first instalment on. The cash share of the non-equity part is 0 for
    tau >= 3, (3 - tau) / 3 for 0 < tau < 3, and 1 from the first instalment on.
    """
    p = PROFILES[profile]
    tau = np.asarray(tau_years, dtype=float)
    e = np.where(tau >= 0, p["e_end"] + (p["e_max"] - p["e_end"]) * np.minimum(tau, GLIDE_YEARS) / GLIDE_YEARS,
                 p["e_end"])
    s = np.where(tau >= CASH_YEARS, 0.0, np.where(tau > 0, (CASH_YEARS - tau) / CASH_YEARS, 1.0))
    n = 1.0 - e
    return np.stack([e, n * (1.0 - s), n * s], axis=-1)


@dataclasses.dataclass
class Plan:
    """The calendar of one child's portfolio: month-ends from t0 to the last instalment."""
    dates: pd.DatetimeIndex
    contrib_mask: np.ndarray   # True on contribution dates
    inst_no: np.ndarray        # 1, 2, ..., n_inst on instalment dates, else 0
    rebal: np.ndarray          # True on January month-ends after t0
    tau_m: np.ndarray          # months from each date to the first instalment
    targets: np.ndarray        # (T+1, 3) target weights in force at each date
    goal: float                # total goal in start-year euros (n_inst equal real instalments)
    contribution: float        # gross amount paid in on each contribution date
    frequency: str
    profile: str
    n_inst: int = YEARS_OF_STUDY   # annual instalments, one per year of study (three by default)

    @property
    def T(self) -> int:
        return len(self.dates) - 1

    @property
    def contrib(self) -> np.ndarray:
        return np.where(self.contrib_mask, float(self.contribution), 0.0)

    @property
    def inst_idx(self) -> np.ndarray:
        return np.flatnonzero(self.inst_no)

    @property
    def t0(self) -> pd.Timestamp:
        return self.dates[0]

    def t(self, j: int) -> pd.Timestamp:
        return self.dates[self.inst_idx[j - 1]]

    def truncate(self, n_months: int) -> "Plan":
        """The first n_months months of the plan (used for the historical part of a projection)."""
        s = slice(0, n_months + 1)
        return dataclasses.replace(self, dates=self.dates[s], contrib_mask=self.contrib_mask[s],
                                   inst_no=self.inst_no[s], rebal=self.rebal[s], tau_m=self.tau_m[s],
                                   targets=self.targets[s])


def make_plan(t0, t1, goal: float = 30_000.0, contribution: float = 200.0, frequency: str = "monthly",
              profile: str = "Balanced", n_inst: int = YEARS_OF_STUDY) -> Plan:
    """Calendar for a portfolio saving from month-end t0 with its first instalment at month-end t1.

    Contributions: at t0, then at every month-end (monthly), at the end of March, June,
    September and December (quarterly) or at the end of December (annual), stopping before t1.
    n_inst annual instalments at t1, t1 + 12 months, ... (three by default: t1, t1 + 12 and
    t1 + 24 months). Targets change only in January.
    """
    if frequency not in FREQUENCIES:
        raise ValueError(f"frequency must be one of {FREQUENCIES}")
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {list(PROFILES)}")
    n_inst = int(n_inst)
    if not 1 <= n_inst <= 6:
        raise ValueError("the number of annual instalments (years of study) must be between 1 and 6")
    m0, m1 = _mnum(month_end(t0)), _mnum(month_end(t1))
    if m1 <= m0:
        raise ValueError("the first instalment must come after the start of saving")
    mn = np.arange(m0, m1 + 12 * (n_inst - 1) + 1)
    dates = pd.DatetimeIndex([_from_mnum(m) for m in mn])
    month = mn % 12 + 1
    if frequency == "monthly":
        mask = np.ones(len(mn), dtype=bool)
    elif frequency == "quarterly":
        mask = month % 3 == 0
    else:
        mask = month == 12
    mask[0] = True
    mask &= mn < m1
    inst_no = np.zeros(len(mn), dtype=int)
    for j in range(1, n_inst + 1):
        inst_no[m1 - m0 + 12 * (j - 1)] = j
    rebal = month == REBALANCE_MONTH
    rebal[0] = False
    tau_m = m1 - mn
    targets = np.empty((len(mn), 3))
    current = glide_weights(tau_m[0] / 12.0, profile)
    for k in range(len(mn)):
        if rebal[k]:
            current = glide_weights(tau_m[k] / 12.0, profile)
        targets[k] = current
    return Plan(dates=dates, contrib_mask=mask, inst_no=inst_no, rebal=rebal, tau_m=tau_m, targets=targets,
                goal=float(goal), contribution=float(contribution), frequency=frequency, profile=profile,
                n_inst=n_inst)


@dataclasses.dataclass
class Child:
    """One child's inputs. 'age' is the age the child reaches during the start year; 'years' is the
    number of years of study, i.e. of annual instalments (three by default)."""
    name: str = "Child"
    age: int = 6
    uni_age: int = 18
    goal: float = 30_000.0
    contribution: float = 200.0
    frequency: str = "monthly"
    profile: str = "Balanced"
    years: int = YEARS_OF_STUDY


def child_plan(child: Child, start_year: int) -> Plan:
    """Saving starts on 1 January of the start year (first contribution at the 31 December close).
    Instalments are paid at the end of September in the years the child turns U, U+1, ...
    (one per year of study: U, U+1 and U+2 by default)."""
    if child.age > child.uni_age:
        raise ValueError(f"{child.name}: age {child.age} is above the university start age {child.uni_age}")
    t0 = pd.Timestamp(year=int(start_year) - 1, month=12, day=31)
    y1 = int(start_year) + int(child.uni_age) - int(child.age)
    t1 = month_end(pd.Timestamp(year=y1, month=INSTALMENT_MONTH, day=1))
    return make_plan(t0, t1, goal=child.goal, contribution=child.contribution, frequency=child.frequency,
                     profile=child.profile, n_inst=child.years)


FLAGSHIP_START = 2010


def flagship_children() -> list:
    """Part 8a: two children aged 6 and 4 in 2010, Balanced, U = 18, EUR 200 a month, EUR 30,000 goal."""
    return [Child("Child 1", age=6, uni_age=18, goal=30_000.0, contribution=200.0, frequency="monthly",
                  profile="Balanced"),
            Child("Child 2", age=4, uni_age=18, goal=30_000.0, contribution=200.0, frequency="monthly",
                  profile="Balanced")]


def instalments_due(plan: Plan, hicp_lag) -> np.ndarray:
    """Instalment due at each date: goal / N x HICP(t-1) / HICP(t0-1), with N = plan.n_inst (3 by
    default); zero on other dates. In a what-if, hicp_lag can be a university-cost index instead
    (see cost_index)."""
    hl = np.asarray(hicp_lag, dtype=float)
    due = plan.goal / plan.n_inst * hl / hl[..., :1]
    return np.where(plan.inst_no > 0, due, 0.0)


def cost_index(plan: Plan, hicp_lag, premium: float = 0.0, from_k: int = 0) -> np.ndarray:
    """What-if index of university costs: the lagged HICP up to date index from_k, then growing
    `premium` a year faster than it (x (1 + premium) ^ (months after from_k / 12))."""
    hl = np.asarray(hicp_lag, dtype=float)
    if not premium:
        return hl
    return hl * (1.0 + premium) ** (np.maximum(np.arange(plan.T + 1) - from_k, 0) / 12.0)


def required_capital(plan: Plan, hicp_lag) -> np.ndarray:
    """Required capital at each date: the instalments not yet paid, valued at that date's prices
    (each one goal / N x HICP(t-1) / HICP(t0-1), the same lagged index as the instalments). Future
    contributions and returns are not counted, so before university it is more than wealth."""
    hl = np.asarray(hicp_lag, dtype=float)
    remaining = plan.n_inst - np.cumsum(plan.inst_no > 0)
    return plan.goal / plan.n_inst * remaining * hl / hl[..., :1]


def funding_ratio(V, required) -> np.ndarray:
    """Funding ratio = portfolio value / required capital (NaN once nothing is still due)."""
    V, req = np.asarray(V, float), np.asarray(required, float)
    return np.divide(V, req, out=np.full(np.broadcast(V, req).shape, np.nan), where=req > 1e-9)


def horizon_text(months: int) -> str:
    if months <= 0:
        return "instalments under way"
    y, m = divmod(int(months), 12)
    parts = ([f"{y} year{'s' if y != 1 else ''}"] if y else []) + ([f"{m} month{'s' if m != 1 else ''}"] if m else [])
    return "university in " + " ".join(parts)


def change_message(date, tau_m: int, w_old, w_pre, w_new) -> str:
    """Plain-language message for one January rebalancing, glide path and market drift separated."""
    eo, ep, en = 100 * w_old[0], 100 * w_pre[0], 100 * w_new[0]
    moved = np.abs(np.asarray(w_new) - np.asarray(w_old)) >= 0.0005
    if moved[0]:
        head = f"{pd.Timestamp(date):%b %Y}: equity target {eo:.1f}% → {en:.1f}%"
    else:
        head = f"{pd.Timestamp(date):%b %Y}: equity target unchanged at {en:.1f}%"
    extra = [f"{name} {100 * w_old[i]:.1f}% → {100 * w_new[i]:.1f}%"
             for i, name in ((1, "bonds"), (2, "cash")) if moved[i]]
    head += (", " + ", ".join(extra) if extra else "") + f" ({horizon_text(tau_m)})."
    action = "rebalanced to the new target" if moved.any() else "rebalanced back to target"
    return f"{head} Market drift had moved equity to {ep:.1f}%; {action}."


def lock_message(date, tau_m: int, fr: float, lock_fr: float, w_pre, w_new) -> str:
    """Message for the January in which the dynamic option locks in the end allocation."""
    return (f"{pd.Timestamp(date):%b %Y}: funding ratio {100 * fr:.0f}% reached the {100 * lock_fr:.0f}% lock-in level "
            f"({horizon_text(tau_m)}), so the money already saved covers what is still due at today's prices. "
            f"Dynamic option: moved to the end allocation ({100 * w_new[0]:.1f}% equity, {100 * w_new[2]:.1f}% cash) "
            f"for good. Market drift had moved equity to {100 * w_pre[0]:.1f}%.")


# ==== NOTEBOOK SECTION 4: BACKTEST ====
def _weights(h: np.ndarray) -> np.ndarray:
    v = h.sum(-1, keepdims=True)
    return np.divide(h, v, out=np.zeros_like(h), where=v > 1e-12)


def _rebalance(h: np.ndarray, w: np.ndarray, tc: float):
    """Trade holdings h (P, n) to weights w, paying tc on the traded value.

    The post-trade value V' solves V' = V - tc * sum|w V' - h| (a contraction, so a few
    fixed-point steps give machine precision); the cost is exactly tc x traded value.
    """
    v = h.sum(1)
    vn = v.copy()
    for _ in range(6):
        vn = v - tc * np.abs(w * vn[:, None] - h).sum(1)
    traded = np.abs(w * vn[:, None] - h).sum(1)
    cost = tc * traded
    vn = v - cost
    return w * vn[:, None], cost, traded


@dataclasses.dataclass
class Run:
    """Result of one portfolio on P return paths. Per-date detail is kept when P <= 50."""
    plan: Plan
    V: np.ndarray            # (P, T+1) value after all operations at each date
    inst_due: np.ndarray     # (P, N), N = plan.n_inst (3 by default)
    inst_paid: np.ndarray    # (P, N)
    inst_short: np.ndarray   # (P, N)
    v_inst: np.ndarray       # (P, N) value just before each instalment is paid
    surplus: np.ndarray      # (P,) net value left after the last instalment
    cost_total: np.ndarray   # (P,)
    rebal_total: np.ndarray  # (P,) traded value in rebalancing trades
    targets: np.ndarray
    tc: float
    rule: str
    cost: np.ndarray | None = None          # (P, T+1)
    traded: np.ndarray | None = None        # (P, T+1) every trade
    rebal_traded: np.ndarray | None = None  # (P, T+1) rebalancing trades only
    gains: np.ndarray | None = None         # (P, T+1) market gains of the month
    pout: np.ndarray | None = None          # (P, T+1) paid out (instalments, plus the surplus at the end)
    w_pre: np.ndarray | None = None         # (P, T+1, n) weights after revaluation, before trading
    w_end: np.ndarray | None = None         # (P, T+1, n) weights after trading
    twr: np.ndarray | None = None           # (P, T) time-weighted monthly returns
    log: list = dataclasses.field(default_factory=list)
    locked_at: np.ndarray | None = None     # (P,) dynamic option: date index of the lock-in, -1 if never

    @property
    def n_full(self) -> np.ndarray:
        return (self.inst_short < 1e-6).sum(1)

    @property
    def fully_funded(self) -> np.ndarray:
        return self.n_full == self.inst_short.shape[1]


def simulate(plan: Plan, R, due, targets=None, tc: float = TC, rule: str = "annual",
             threshold: float = 0.05, hicp_lag=None, lock_fr: float = LOCK_FR) -> Run:
    """Run one portfolio rule through a plan on P return paths at once.

    R: (T, n) or (P, T, n) monthly returns; R[:, k-1] is the return from date k-1 to date k.
    due: instalment amounts, (T+1,) or (P, T+1). targets: None for the strategy's glide path,
    or constant weights for a benchmark.

    At every month-end, in this order:
      1. holdings are revalued with the month's returns;
      2. in January, full rebalancing to the target in force (rule 'threshold' also rebalances
         at any month-end when a weight is more than 5 pp from target; rule 'contrib_only'
         never sells);
      3. on an instalment date, assets are sold pro rata to pay the instalment net of costs;
         if they are not enough, everything is paid and the shortfall recorded; the last
         instalment liquidates the portfolio and the rest is the surplus;
      4. on a contribution date the contribution is invested at the target weights (rule
         'contrib_only': in the assets furthest below target, in proportion to the gap).
    The weights after these steps earn the next month's returns.

    Rule 'dynamic' (an option, not the main strategy; needs hicp_lag): at each January before the
    first instalment the funding ratio (value before trading / required_capital) is checked; once
    it reaches lock_fr, that path's target becomes the end allocation (E_end in equity, the rest
    in cash) for good. Otherwise it follows the static glide path, so it never holds more risk.
    """
    if rule not in RULE_NAMES:
        raise ValueError(f"rule must be one of {list(RULE_NAMES)}")
    R = np.asarray(R, dtype=float)
    if R.ndim == 2:
        R = R[None]
    P, T, n = R.shape
    if T != plan.T:
        raise ValueError(f"the returns cover {T} months but the plan needs {plan.T}")
    tg = plan.targets if targets is None else np.tile(np.asarray(targets, dtype=float), (T + 1, 1))
    if tg.shape[1] != n:
        raise ValueError("targets and returns have different numbers of assets")
    due = np.broadcast_to(np.asarray(due, dtype=float), (P, T + 1))
    contrib = plan.contrib
    detail = P <= 50
    N = plan.n_inst
    dynamic = rule == "dynamic"
    if dynamic:
        if targets is not None or hicp_lag is None or n != 3:
            raise ValueError("the dynamic rule applies to the strategy's glide path and needs hicp_lag")
        req = np.broadcast_to(required_capital(plan, hicp_lag), (P, T + 1))
        end_w = glide_weights(0.0, plan.profile)
        cur = np.tile(tg[0], (P, 1))            # target in force on each path
        locked = np.zeros(P, dtype=bool)
        locked_at = np.full(P, -1)
        tg_path0 = np.empty((T + 1, n))
    h = np.zeros((P, n))
    V = np.zeros((P, T + 1))
    inst_due, inst_paid, inst_short, v_inst = (np.zeros((P, N)) for _ in range(4))
    surplus, cost_total, rebal_total = np.zeros(P), np.zeros(P), np.zeros(P)
    if detail:
        cost, traded, rebal_traded, gains, pout = (np.zeros((P, T + 1)) for _ in range(5))
        w_pre, w_end = np.zeros((P, T + 1, n)), np.zeros((P, T + 1, n))
    log = []
    for k in range(T + 1):
        c_k, trd_k, out_k = np.zeros(P), np.zeros(P), np.zeros(P)
        # 1. revaluation
        if k:
            if detail:
                gains[:, k] = (h * R[:, k - 1]).sum(1)
            h = h * (1.0 + R[:, k - 1])
        if detail:
            w_pre[:, k] = _weights(h)
        # 2. rebalancing
        val = h.sum(1)
        do = np.full(P, rule != "contrib_only" and bool(plan.rebal[k]))
        if rule == "threshold" and k:
            do |= np.abs(_weights(h) - tg[k]).max(1) > threshold
        do &= val > 1e-12
        r_k = np.zeros(P)
        if dynamic and plan.rebal[k]:
            w_old_k = cur.copy()
            newly = np.zeros(P, dtype=bool)
            fr = np.divide(val, req[:, k], out=np.zeros(P), where=req[:, k] > 1e-9)
            if plan.tau_m[k] > 0:
                newly = ~locked & (fr >= lock_fr)
                locked |= newly
                locked_at[newly] = k
            cur = np.where(locked[:, None], end_w, tg[k])
        if do.any():
            h_new, cst, trd = _rebalance(h[do], cur[do] if dynamic else tg[k], tc)
            h[do] = h_new
            c_k[do] += cst
            trd_k[do] += trd
            r_k[do] = trd
            rebal_total += r_k
        if plan.rebal[k] and P == 1 and n == 3:
            if dynamic:
                msg = (lock_message(plan.dates[k], plan.tau_m[k], fr[0], lock_fr, w_pre[0, k], cur[0]) if newly[0]
                       else change_message(plan.dates[k], plan.tau_m[k], w_old_k[0], w_pre[0, k], cur[0]))
                log.append({"date": plan.dates[k], "tau_m": int(plan.tau_m[k]), "w_old": w_old_k[0].copy(),
                            "w_pre": w_pre[0, k].copy(), "w_new": cur[0].copy(), "traded": float(r_k[0]),
                            "cost": float(c_k[0]), "message": msg, "funding_ratio": float(fr[0]),
                            "locked": bool(newly[0])})
            else:
                log.append({"date": plan.dates[k], "tau_m": int(plan.tau_m[k]), "w_old": tg[k - 1].copy(),
                            "w_pre": w_pre[0, k].copy(), "w_new": tg[k].copy(), "traded": float(r_k[0]),
                            "cost": float(c_k[0]),
                            "message": change_message(plan.dates[k], plan.tau_m[k], tg[k - 1], w_pre[0, k], tg[k])})
        if dynamic:
            tg_path0[k] = cur[0]
        # 3. instalments
        j = int(plan.inst_no[k])
        if j:
            inst = due[:, k]
            val = h.sum(1)
            v_inst[:, j - 1] = val
            if j < N:
                need = inst / (1.0 - tc)
                full = need <= val
                sold = np.where(full, need, val)
                paid_out = np.where(full, inst, val * (1.0 - tc))
                frac = np.divide(sold, val, out=np.ones(P), where=val > 1e-12)
                h = h * (1.0 - frac)[:, None]
            else:
                sold = val
                paid_out = val * (1.0 - tc)
                h = np.zeros_like(h)
                surplus = np.maximum(paid_out - inst, 0.0)
            inst_due[:, j - 1] = inst
            inst_paid[:, j - 1] = np.minimum(paid_out, inst)
            inst_short[:, j - 1] = np.maximum(inst - paid_out, 0.0)
            c_k += sold - paid_out
            trd_k += sold
            out_k = paid_out
        # 4. contributions
        if contrib[k] > 0:
            net = contrib[k] / (1.0 + tc)
            if rule == "contrib_only":
                gap = tg[k] * (h.sum(1, keepdims=True) + net) - h
                pos = np.maximum(gap, 0.0)
                alloc = pos / pos.sum(1, keepdims=True)
            else:
                alloc = cur if dynamic else tg[k]
            h = h + net * alloc
            c_k += contrib[k] - net
            trd_k += net
        V[:, k] = h.sum(1)
        cost_total += c_k
        if detail:
            cost[:, k], traded[:, k], rebal_traded[:, k], pout[:, k] = c_k, trd_k, r_k, out_k
            w_end[:, k] = _weights(h)
    run = Run(plan=plan, V=V, inst_due=inst_due, inst_paid=inst_paid, inst_short=inst_short, v_inst=v_inst,
              surplus=surplus, cost_total=cost_total, rebal_total=rebal_total, targets=tg_path0 if dynamic else tg,
              tc=tc, rule=rule, log=log, locked_at=locked_at if dynamic else None)
    if detail:
        den = V[:, :-1]
        ok = den > 1e-9
        num = V[:, 1:] - contrib[None, 1:] + pout[:, 1:]
        twr = np.where(ok, num / np.where(ok, den, 1.0) - 1.0, np.nan)
        run.cost, run.traded, run.rebal_traded, run.gains, run.pout = cost, traded, rebal_traded, gains, pout
        run.w_pre, run.w_end, run.twr = w_pre, w_end, twr
    return run


@dataclasses.dataclass
class Backtest:
    """The strategy and its three benchmarks on the same plan, contributions and instalments."""
    plan: Plan
    runs: dict          # "Strategy", "B1", "B2", "B3" -> Run
    rf: np.ndarray      # (T+1,) monthly risk-free return of each month
    infl: np.ndarray    # (T+1,) HICP inflation of each month
    hicp: np.ndarray    # (T+1,) HICP of each month
    hicp_lag: np.ndarray
    name: str = ""


PORTFOLIOS = {
    "Strategy": "Glide-path strategy",
    "B1": "B1: 60/40 IWDA/SXRP",
    "B2": "B2: savings account",
    "B3": "B3: starting mix held constant",
}


def run_portfolios(plan: Plan, R, sav, due, tc: float = TC, rule: str = "annual", hicp_lag=None,
                   lock_fr: float = LOCK_FR) -> dict:
    """The strategy (with its rule) and the three benchmarks (always annual rebalancing)."""
    return {
        "Strategy": simulate(plan, R, due, tc=tc, rule=rule, hicp_lag=hicp_lag, lock_fr=lock_fr),
        "B1": simulate(plan, R, due, targets=B1_WEIGHTS, tc=tc),
        "B2": simulate(plan, sav, due, targets=(1.0,), tc=0.0),
        "B3": simulate(plan, R, due, targets=plan.targets[0], tc=tc),
    }


def backtest_plan(data: MarketData, plan: Plan, tc: float = TC, rule: str = "annual", name: str = "",
                  lock_fr: float = LOCK_FR) -> Backtest:
    """Historical backtest of a plan that lies entirely inside the data."""
    m = data.monthly.reindex(plan.dates)
    if m[RET_COLS].iloc[1:].isna().any().any():
        raise ValueError("the plan runs beyond the data; use project_child() for a projection")
    R = m[RET_COLS].to_numpy()[1:]
    sav = m[["r_sav"]].to_numpy()[1:]
    hl = m["hicp_lag"].to_numpy()
    due = instalments_due(plan, hl)
    return Backtest(plan=plan, runs=run_portfolios(plan, R, sav, due, tc, rule, hl, lock_fr),
                    rf=m["rf"].to_numpy(), infl=m["infl"].to_numpy(), hicp=m["hicp"].to_numpy(), hicp_lag=hl, name=name)


def backtest_child(data: MarketData, child: Child, start_year: int, tc: float = TC, rule: str = "annual",
                   lock_fr: float = LOCK_FR) -> Backtest:
    return backtest_plan(data, child_plan(child, start_year), tc, rule, name=child.name, lock_fr=lock_fr)


def allocation_log(bt: Backtest) -> pd.DataFrame:
    """One row per January rebalancing: old target, drifted weights, new target, the two parts."""
    rows = []
    for e in bt.runs["Strategy"].log:
        glide, drift = e["w_new"] - e["w_old"], e["w_old"] - e["w_pre"]
        rows.append({"date": e["date"], "months_to_first": e["tau_m"],
                     **{f"old_{a}": e["w_old"][i] for i, a in enumerate(ASSETS)},
                     **{f"pre_{a}": e["w_pre"][i] for i, a in enumerate(ASSETS)},
                     **{f"new_{a}": e["w_new"][i] for i, a in enumerate(ASSETS)},
                     "glide_equity": glide[0], "drift_equity": drift[0],
                     "traded": e["traded"], "cost": e["cost"], "message": e["message"],
                     **({"funding_ratio": e["funding_ratio"], "locked": e["locked"]} if "locked" in e else {})})
    return pd.DataFrame(rows)


def rolling_windows(data: MarketData, first: str = "2009-12-31", last: str = "2016-10-31", years_to_first: int = 8,
                    contribution: float = 300.0, goal: float = 30_000.0, profile: str = "Balanced") -> pd.DataFrame:
    """Part 8b: one child from every start month, first instalment 8 years later, three instalments."""
    rows = []
    for t0 in pd.date_range(first, last, freq=ME):
        plan = make_plan(t0, _from_mnum(_mnum(t0) + 12 * years_to_first), goal, contribution, "monthly", profile)
        bt = backtest_plan(data, plan)
        for name in bt.runs:
            rows.append({"start": t0, "portfolio": name, **client_outcome(bt, name)})
    return pd.DataFrame(rows)


def sensitivity(data: MarketData, children=None, start_year: int = FLAGSHIP_START, profiles=tuple(PROFILES),
                rules=tuple(RULES), costs=(0.0, 0.001, 0.0025)) -> pd.DataFrame:
    """Part 8c: risk profile x rebalancing rule x transaction cost, for the flagship children."""
    children = children or flagship_children()
    rows = []
    for child in children:
        for prof in profiles:
            plan = child_plan(dataclasses.replace(child, profile=prof), start_year)
            m = data.monthly.reindex(plan.dates)
            R, hl = m[RET_COLS].to_numpy()[1:], m["hicp_lag"].to_numpy()
            due = instalments_due(plan, hl)
            for rule in rules:
                for tc in costs:
                    run = simulate(plan, R, due, tc=tc, rule=rule)
                    bt = Backtest(plan=plan, runs={"Strategy": run}, rf=m["rf"].to_numpy(),
                                  infl=m["infl"].to_numpy(), hicp=m["hicp"].to_numpy(), hicp_lag=hl)
                    perf = performance(run.twr[0], bt.rf[1:], bt.infl[1:])
                    out = client_outcome(bt, "Strategy")
                    rows.append({"child": child.name, "profile": prof, "rule": rule, "tc": tc,
                                 "cagr": perf["cagr"], "vol": perf["vol"], "max_dd": perf["max_dd"],
                                 "ret_2022": calendar_returns(plan, run.twr[0]).get(2022, np.nan),
                                 "n_full": out["n_full"], "net_real": out["net_real"],
                                 "costs": out["total_costs"], "turnover": out["turnover"]})
    return pd.DataFrame(rows)


# ==== NOTEBOOK SECTION 5: PERFORMANCE ====
def newey_west_ols(y, x, lags: int = 4):
    """OLS of y on a constant and x, with Newey-West (1987) Bartlett-kernel standard errors
    (no small-sample correction). Returns (coefficients, standard errors, t-statistics)."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    X = np.column_stack([np.ones_like(x), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ X.T @ y
    xu = X * (y - X @ b)[:, None]
    S = xu.T @ xu
    for lag in range(1, lags + 1):
        G = xu[lag:].T @ xu[:-lag]
        S += (1.0 - lag / (lags + 1.0)) * (G + G.T)
    se = np.sqrt(np.diag(xtx_inv @ S @ xtx_inv))
    return b, se, b / se


def max_drawdown(r) -> float:
    r = np.asarray(r, float)
    r = r[~np.isnan(r)]
    idx = np.r_[1.0, np.cumprod(1.0 + r)]
    return float((idx / np.maximum.accumulate(idx) - 1.0).min())


def performance(twr, rf, infl, bench=None, lags: int = 4) -> dict:
    """Risk and return statistics of a monthly time-weighted return series.

    Annualised average return = 12 x mean; CAGR nominal and real (deflated by that month's HICP);
    volatility = sqrt(12) x std; Sharpe = 12 mean(excess) / (sqrt(12) std(excess)); alpha and
    beta from the OLS of excess returns on the benchmark's excess returns (alpha x 12, beta not
    annualised, Newey-West t-statistics); information ratio = sqrt(12) mean(active) / std(active).
    """
    r, rf, infl = (np.asarray(a, float) for a in (twr, rf, infl))
    ok = ~np.isnan(r)
    r, rfo, io_ = r[ok], rf[ok], infl[ok]
    n = len(r)
    x = r - rfo
    out = {
        "months": n,
        "ann_mean": 12.0 * r.mean(),
        "cagr": np.prod(1.0 + r) ** (12.0 / n) - 1.0,
        "cagr_real": np.prod((1.0 + r) / (1.0 + io_)) ** (12.0 / n) - 1.0,
        "vol": np.sqrt(12.0) * r.std(ddof=1),
        "sharpe": 12.0 * x.mean() / (np.sqrt(12.0) * x.std(ddof=1)),
        "max_dd": max_drawdown(r),
    }
    if bench is not None:
        b_all = np.asarray(bench, float)
        common = ~np.isnan(np.asarray(twr, float)) & ~np.isnan(b_all)
        rp, rb, f = np.asarray(twr, float)[common], b_all[common], rf[common]
        coef, se, t = newey_west_ols(rp - f, rb - f, lags)
        active = rp - rb
        sd = active.std(ddof=1)
        out.update({"alpha": 12.0 * coef[0], "beta": coef[1], "alpha_t": t[0], "beta_t": t[1],
                    "active": 12.0 * active.mean(), "tracking_error": np.sqrt(12.0) * sd,
                    "ir": np.sqrt(12.0) * active.mean() / sd if sd > 1e-12 else np.nan})
    return {k: float(v) for k, v in out.items()}


def irr_annual(cashflows) -> float:
    """Annualised internal rate of return of monthly cash flows (bisection on the monthly rate)."""
    cf = np.asarray(cashflows, float)
    k = np.arange(len(cf))

    def npv(rate):
        return float(np.sum(cf / (1.0 + rate) ** k))

    lo, hi = -0.05, 0.05
    f_lo, f_hi = npv(lo), npv(hi)
    if np.sign(f_lo) == np.sign(f_hi):
        return float("nan")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f_mid = npv(mid)
        if np.sign(f_mid) == np.sign(f_lo):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return float((1.0 + 0.5 * (lo + hi)) ** 12 - 1.0)


def calendar_returns(plan: Plan, twr) -> dict:
    """Time-weighted return of each full calendar year in the plan."""
    s = pd.Series(np.asarray(twr, float), index=plan.dates[1:]).dropna()
    out = {}
    for y, g in s.groupby(s.index.year):
        if len(g) == 12:
            out[int(y)] = float(np.prod(1.0 + g.to_numpy()) - 1.0)
    return out


def client_outcome(bt: Backtest, name: str = "Strategy") -> dict:
    """Instalments paid against instalments due, shortfall or surplus, IRR, costs and turnover.
    Amounts 'real' are in start-year euros, deflated with the same lagged HICP as the instalments."""
    run, plan = bt.runs[name], bt.plan
    i = plan.inst_idx
    defl = bt.hicp_lag[0] / bt.hicp_lag
    flows = -plan.contrib + run.pout[0]
    real_flows = flows * bt.hicp[0] / bt.hicp
    short, surplus = run.inst_short[0], float(run.surplus[0])
    live = run.V[0, :-1] > 1e-9
    return {
        "contributions": float(plan.contrib.sum()),
        "due": float(run.inst_due[0].sum()),
        "paid": float(run.inst_paid[0].sum()),
        "n_full": int(run.n_full[0]),
        "shortfall": float(short.sum()),
        "surplus": surplus,
        "net": surplus - float(short.sum()),
        "shortfall_real": float((short * defl[i]).sum()),
        "surplus_real": surplus * float(defl[i[-1]]),
        "net_real": surplus * float(defl[i[-1]]) - float((short * defl[i]).sum()),
        "wealth_t1": float(run.v_inst[0, 0]),
        "wealth_t1_real": float(run.v_inst[0, 0] * defl[i[0]]),
        "irr": irr_annual(flows),
        "irr_real": irr_annual(real_flows),
        "total_costs": float(run.cost_total[0]),
        "turnover": float(run.rebal_total[0] / 2.0 / run.V[0, :-1][live].mean() / (plan.T / 12.0)),
    }


def summary_table(bt: Backtest, cost_free: Backtest | None = None) -> pd.DataFrame:
    """Per-portfolio statistics over the child's window (first contribution to third instalment)."""
    rows = {}
    b1 = bt.runs["B1"].twr[0]
    for name, run in bt.runs.items():
        perf = performance(run.twr[0], bt.rf[1:], bt.infl[1:], bench=None if name in ("B1", "B2") else b1)
        row = {**perf, **client_outcome(bt, name)}
        if cost_free is not None:
            row["cost_drag"] = performance(cost_free.runs[name].twr[0], bt.rf[1:], bt.infl[1:])["cagr"] - perf["cagr"]
        rows[name] = row
    return pd.DataFrame(rows).T


def risk_by_phase(bt: Backtest, name: str = "Strategy") -> pd.DataFrame:
    """Return and risk before the glide path starts, during it and in the payout years."""
    run, plan = bt.runs[name], bt.plan
    tau = plan.tau_m[:-1]
    r = run.twr[0]
    eq = run.w_end[0, :-1, 0]
    phases = {"10+ years to the first instalment": tau >= 120,
              "Glide path (under 10 years)": (tau > 0) & (tau < 120),
              "Payout years": tau <= 0}
    rows = {}
    for label, mask in phases.items():
        rr = r[mask & ~np.isnan(r)]
        if len(rr) < 2:
            continue
        rows[label] = {"months": len(rr), "avg_equity": float(eq[mask].mean()), "ann_mean": 12.0 * rr.mean(),
                       "vol": np.sqrt(12.0) * rr.std(ddof=1), "worst_month": rr.min()}
    return pd.DataFrame(rows).T


def contribution_needed(plan: Plan, R, due, targets=None, tc: float = TC, rule: str = "annual") -> np.ndarray:
    """Contribution per date that exactly funds all the instalments (three by default), on each path.

    Every cost is proportional to traded value, so wealth is proportional to the contribution
    level: with W1 = c x G (the value at the first instalment of 1 euro per contribution date),
    the instalments are paid in full exactly when W1 >= PV, the instalments discounted with the
    path's own growth after t1 and grossed up for selling costs. Hence c* = PV / G, and a path
    pays everything exactly when c >= c*. Not defined for the dynamic option, whose lock-in date
    depends on the contribution (so wealth is no longer proportional to it).
    """
    if rule == "dynamic":
        raise ValueError("the contribution needed is defined for the static rules only")
    unit = dataclasses.replace(plan, contribution=1.0)
    due = np.atleast_2d(np.asarray(due, float))
    r0 = simulate(unit, R, np.zeros_like(due), targets=targets, tc=tc, rule=rule)
    g = r0.v_inst
    i = plan.inst_idx
    pv = due[:, i[0]]
    for j in range(1, len(i)):
        pv = pv + due[:, i[j]] * g[:, 0] / g[:, j]
    return pv / (1.0 - tc) / g[:, 0]


def reproducibility_metrics(data: MarketData) -> dict:
    """Flagship metrics printed by the notebook and shown in the app: they must match exactly."""
    out = {}
    for child in flagship_children():
        bt = backtest_child(data, child, FLAGSHIP_START)
        p = performance(bt.runs["Strategy"].twr[0], bt.rf[1:], bt.infl[1:], bench=bt.runs["B1"].twr[0])
        o = client_outcome(bt, "Strategy")
        out[child.name] = {k: round(float(v), 6) for k, v in (
            ("ann_mean", p["ann_mean"]), ("vol", p["vol"]), ("sharpe", p["sharpe"]), ("alpha", p["alpha"]),
            ("beta", p["beta"]), ("ir", p["ir"]), ("max_dd", p["max_dd"]), ("surplus_eur", o["surplus"]),
            ("n_full", o["n_full"]))}
    return out


# ==== NOTEBOOK SECTION 6: ROBUSTNESS AND MONTE CARLO ====
MC_PATHS = 5000
MC_SEED = 2270
MC_MEAN_BLOCK = 12
# Lower-return variant: J.P. Morgan Asset Management, 2027 Long-Term Capital Market Assumptions
# (published 19 Oct 2026): "Global equities are projected to return 7.5% (USD)" a year over 10-15 years.
# Applied here as the long-run equity CAGR in euros (expected currency moves are not modelled).
LOWER_EQUITY_CAGR = 0.075
PRIIPS_BANDS = (0.005, 0.05, 0.12, 0.20, 0.30, 0.80)


def stationary_bootstrap_indices(n_obs: int, n_paths: int, length: int, mean_block: float = MC_MEAN_BLOCK,
                                 seed: int = MC_SEED) -> np.ndarray:
    """Politis and Romano (1994) stationary bootstrap: blocks of geometric length with mean
    `mean_block`, a uniform random start for each block, wrapping around the sample end."""
    rng = np.random.default_rng(seed)
    idx = np.empty((n_paths, length), dtype=np.int64)
    if length == 0:
        return idx
    new_block = rng.random((n_paths, length)) < 1.0 / mean_block
    fresh = rng.integers(0, n_obs, size=(n_paths, length))
    idx[:, 0] = fresh[:, 0]
    for t in range(1, length):
        idx[:, t] = np.where(new_block[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n_obs)
    return idx


@dataclasses.dataclass
class Paths:
    R: np.ndarray         # (P, T, 3)
    sav: np.ndarray       # (P, T, 1)
    rf: np.ndarray        # (P, T)
    infl: np.ndarray      # (P, T)
    hicp: np.ndarray      # (P, T+1) index of the month of each date
    hicp_lag: np.ndarray  # (P, T+1) index of the month before each date
    n_hist: int           # months taken from history before the simulation starts


def equity_scale(data: MarketData, equity_cagr: float) -> float:
    """Monthly factor on gross equity returns that moves the sample's equity CAGR to equity_cagr
    (volatility of log returns and all correlations stay as they are)."""
    r = data.R[:, 0]
    hist = np.prod(1.0 + r) ** (12.0 / len(r)) - 1.0
    return float(((1.0 + equity_cagr) / (1.0 + hist)) ** (1.0 / 12.0))


def scenario_paths(data: MarketData, plan: Plan, as_of=None, n_paths: int = MC_PATHS, seed: int = MC_SEED,
                   equity_cagr: float | None = None, state: str | None = None, state_window: int | None = None,
                   crash=None) -> Paths:
    """Return paths for a plan: months up to `as_of` (default: the end of the data) come from
    history, later months from a stationary bootstrap of the historical months. Each path draws
    the same months for equity, bonds, cash, inflation, the savings rate and the risk-free rate.

    The draws for the months up to the third instalment do not depend on the number of
    instalments (later months use seed + 2), so plans that differ only in the years of study
    share their paths. Economic-state scenarios (Section 6C): with `state`, the simulated months
    are drawn only from the historical months of that state (see economic_states), all of them
    or, with `state_window`, only the last `state_window` months up to the first instalment (the
    other months stay exactly as in the plain bootstrap). `crash` = (date, fall) is a what-if:
    equity loses `fall` (e.g. 0.30) in that simulated month on every path, on top of the month's
    drawn return."""
    as_of = data.dates[-1] if as_of is None else month_end(as_of)
    if plan.t0 > as_of or plan.t0 < data.dates[0]:
        raise ValueError("the plan must start inside the data, on or before the simulation date")
    T = plan.T
    n_hist = int((plan.dates[1:] <= as_of).sum())
    hist = data.monthly.reindex(plan.dates[1:n_hist + 1])
    pool = data.monthly.iloc[1:]
    pool_R = pool[RET_COLS].to_numpy().copy()
    if equity_cagr is not None:
        pool_R[:, 0] = (1.0 + pool_R[:, 0]) * equity_scale(data, equity_cagr) - 1.0
    n_sim = T - n_hist
    base = max(n_sim - 12 * (plan.n_inst - YEARS_OF_STUDY), 0)
    idx = stationary_bootstrap_indices(len(pool), n_paths, base, seed=seed)[:, :n_sim]
    if n_sim > base:
        idx = np.concatenate([idx, stationary_bootstrap_indices(len(pool), n_paths, n_sim - base, seed=seed + 2)], axis=1)
    if state is not None:
        members = np.flatnonzero(economic_states(data).to_numpy() == state)
        if not len(members):
            raise ValueError(f"no historical month is in the state '{state}'")
        tau_sim = plan.tau_m[n_hist + 1:]
        window = np.ones(n_sim, dtype=bool) if state_window is None else (tau_sim >= 0) & (tau_sim < state_window)
        if window.any():
            sub = stationary_bootstrap_indices(len(members), n_paths, int(window.sum()), seed=seed + 1)
            idx[:, window] = members[sub]

    def stack(h, sim):
        return np.concatenate([np.broadcast_to(h, (n_paths,) + h.shape), sim], axis=1)

    R = stack(hist[RET_COLS].to_numpy(), pool_R[idx])
    if crash is not None:
        k = int(plan.dates.get_loc(month_end(crash[0])))
        if k <= n_hist:
            raise ValueError("the crash month must come after the end of the data")
        R[:, k - 1, 0] = (1.0 + R[:, k - 1, 0]) * (1.0 - float(crash[1])) - 1.0
    sav = stack(hist[["r_sav"]].to_numpy(), pool[["r_sav"]].to_numpy()[idx])
    rf = stack(hist["rf"].to_numpy(), pool["rf"].to_numpy()[idx])
    infl = stack(hist["infl"].to_numpy(), pool["infl"].to_numpy()[idx])
    level = np.empty((n_paths, T + 1))
    level[:, 0] = data.hicp.loc[plan.t0]
    if n_hist:
        level[:, 1:n_hist + 1] = data.hicp.reindex(plan.dates[1:n_hist + 1]).to_numpy()
    for k in range(n_hist + 1, T + 1):
        level[:, k] = level[:, k - 1] * (1.0 + infl[:, k - 1])
    lag = np.empty_like(level)
    lag[:, 0] = data.hicp.loc[plan.t0 - MONTH]
    lag[:, 1:] = level[:, :-1]
    return Paths(R=R, sav=sav, rf=rf, infl=infl, hicp=level, hicp_lag=lag, n_hist=n_hist)


def monte_carlo(data: MarketData, plan: Plan, as_of=None, n_paths: int = MC_PATHS, seed: int = MC_SEED,
                equity_cagr: float | None = None, portfolios=("Strategy",), rule: str = "annual",
                lock_fr: float = LOCK_FR, premium: float = 0.0, state: str | None = None,
                state_window: int | None = None, crash=None, cstar: bool = True) -> dict:
    """Simulate a plan on bootstrap paths with the same engine as the backtest.

    `rule` applies to the strategy only (benchmarks always rebalance annually). The contribution
    needed (c*) always refers to the main, static glide path, also when rule = 'dynamic'.
    `premium` (university costs growing that much faster than the HICP each year after as_of),
    `state`, `state_window` and `crash` are the what-if and economic-state options."""
    paths = scenario_paths(data, plan, as_of, n_paths, seed, equity_cagr, state, state_window, crash)
    cost = cost_index(plan, paths.hicp_lag, premium, paths.n_hist)
    due = instalments_due(plan, cost)
    spec = {"Strategy": (paths.R, None, TC), "B1": (paths.R, B1_WEIGHTS, TC),
            "B2": (paths.sav, (1.0,), 0.0), "B3": (paths.R, plan.targets[0], TC)}
    out = {"plan": plan, "paths": paths, "cost": cost, "due": due, "runs": {}, "cstar": {}, "summary": {}}
    for name in portfolios:
        R, targets, tc = spec[name]
        if name == "Strategy" and rule != "annual":
            run = simulate(plan, R, due, tc=tc, rule=rule, hicp_lag=cost, lock_fr=lock_fr)
        else:
            run = simulate(plan, R, due, targets=targets, tc=tc)
        cs = contribution_needed(plan, R, due, targets=targets, tc=tc) if cstar else None
        out["runs"][name], out["cstar"][name] = run, cs
        out["summary"][name] = mc_summary(plan, run, paths, cs, cost)
    return out


def mc_summary(plan: Plan, run: Run, paths: Paths, cstar=None, cost=None) -> dict:
    """Probabilities and percentiles across paths; real amounts in start-year euros.

    Also the funding ratio at the first instalment (wealth just before it / all the instalments
    at that date's prices; `cost` is the index of university costs, by default the lagged HICP)
    and, for the dynamic option, the share of paths that locked in."""
    i = plan.inst_idx
    defl = paths.hicp_lag[:, :1] / paths.hicp_lag
    w1_real = run.v_inst[:, 0] * defl[:, i[0]]
    short_real = (run.inst_short * defl[:, i]).sum(1)
    net_real = run.surplus * defl[:, i[-1]] - short_real
    full = run.fully_funded
    s = {"paths": int(len(full)), "p_full": float(full.mean()), "p_short": float(1.0 - full.mean()),
         "exp_short_real": float(short_real[~full].mean()) if (~full).any() else 0.0}
    for q in (10, 50, 90):
        s[f"w1_real_p{q}"] = float(np.percentile(w1_real, q))
        s[f"net_real_p{q}"] = float(np.percentile(net_real, q))
    if cstar is not None:
        s["c_p50"], s["c_p80"] = float(np.percentile(cstar, 50)), float(np.percentile(cstar, 80))
        for q in (90, 95):
            s[f"c_p{q}"] = float(np.percentile(cstar, q))
    c = paths.hicp_lag if cost is None else np.asarray(cost, float)
    fr1 = run.v_inst[:, 0] / (plan.goal * c[:, i[0]] / c[:, 0])
    for q in (10, 50, 90):
        s[f"fr1_p{q}"] = float(np.percentile(fr1, q))
    s["p_fr1_ge1"] = float((fr1 >= 1.0).mean())
    if run.locked_at is not None:
        lk = run.locked_at >= 0
        s["p_locked"] = float(lk.mean())
        s["lock_months_before_p50"] = float(np.median(plan.tau_m[run.locked_at[lk]])) if lk.any() else None
    return s


def mc_fan(run: Run, paths: Paths, qs=(10, 50, 90)) -> np.ndarray:
    """Percentiles of wealth in start-year euros at each date, shape (len(qs), T+1)."""
    return np.percentile(run.V * (paths.hicp_lag[:, :1] / paths.hicp_lag), qs, axis=0)


def fr_fan(run: Run, paths: Paths, cost=None, qs=(10, 50, 90)) -> np.ndarray:
    """Percentiles of the funding ratio at each date before the first instalment, (len(qs), t1)."""
    plan = run.plan
    i0 = int(plan.inst_idx[0])
    req = required_capital(plan, paths.hicp_lag if cost is None else cost)
    return np.percentile(funding_ratio(run.V[:, :i0], req[:, :i0]), qs, axis=0)


def percentile_of(sample, value) -> float:
    """Share of simulated values at or below a realised value, in percent."""
    return float((np.asarray(sample) <= value).mean() * 100.0)


def sri_class(vol: float) -> int:
    """PRIIPs market-risk class (1-7) for an annualised volatility (approximation of the SRI)."""
    return 1 + int(sum(vol >= b for b in PRIIPS_BANDS))


def sri_table(data: MarketData) -> pd.DataFrame:
    """Annualised volatility of each profile's starting and final target mix over the sample
    (monthly rebalanced, no costs), mapped to the PRIIPs volatility bands."""
    rows = []
    for prof in PROFILES:
        for phase, tau in (("start", GLIDE_YEARS), ("end", 0.0)):
            w = glide_weights(tau, prof)
            r = data.R @ w
            vol = float(np.sqrt(12.0) * r.std(ddof=1))
            rows.append({"profile": prof, "phase": phase, "equity": w[0], "bonds": w[1], "cash": w[2],
                         "vol": vol, "sri": sri_class(vol)})
    return pd.DataFrame(rows)


def project_child(data: MarketData, child: Child, start_year: int, n_paths: int = MC_PATHS,
                  seed: int = MC_SEED, rule: str = "annual", lock_fr: float = LOCK_FR) -> dict:
    """What the app shows for one child: the historical backtest up to the end of the data and,
    if the plan runs beyond it, a simulation that starts from the portfolio actually held then.
    rule = 'dynamic' switches on the dynamic glide-path option (the contribution needed stays
    the one of the main, static glide path)."""
    plan = child_plan(child, start_year)
    end = data.dates[-1]
    if plan.dates[-1] <= end:
        bt = backtest_plan(data, plan, rule=rule, name=child.name, lock_fr=lock_fr)
        R = data.monthly.reindex(plan.dates)[RET_COLS].to_numpy()[1:]
        cstar = float(contribution_needed(plan, R, instalments_due(plan, bt.hicp_lag))[0])
        return {"plan": plan, "historical": bt, "mc": None, "cstar_hist": cstar, "n_hist": plan.T}
    n_hist = int((plan.dates[1:] <= end).sum())
    hist = backtest_plan(data, plan.truncate(n_hist), rule=rule, name=child.name, lock_fr=lock_fr) if n_hist >= 2 else None
    mc = monte_carlo(data, plan, as_of=end, n_paths=n_paths, seed=seed, rule=rule, lock_fr=lock_fr)
    return {"plan": plan, "historical": hist, "mc": mc, "cstar_hist": None, "n_hist": n_hist}


def status_at(data: MarketData, plan: Plan, run: Run) -> dict:
    """The app's indicators at the last date with data: time to the first instalment, the amount
    still to go (instalments not yet paid, at today's prices with the lagged HICP, minus current
    wealth; future returns and contributions are ignored) and the funding ratio (current wealth /
    those instalments, i.e. the share of what is still due that is already saved)."""
    asof = min(data.dates[-1], plan.dates[-1])
    k = int(plan.dates.get_loc(asof))
    factor = float(data.hicp.loc[asof - MONTH] / data.hicp.loc[plan.t0 - MONTH])
    remaining = int((plan.inst_idx > k).sum())
    wealth = float(run.V[0, k])
    due_now = plan.goal / plan.n_inst * remaining * factor
    months = int(plan.tau_m[k])
    if months > 0:
        y, m = divmod(months, 12)
        left = " ".join(([f"{y} year{'s' if y != 1 else ''}"] if y else []) +
                        ([f"{m} month{'s' if m != 1 else ''}"] if m else [])) + " to go"
    else:
        left = "instalments under way" if remaining else "all instalments paid"
    return {"as_of": asof, "months_to_first": months, "time_left": left, "wealth": wealth,
            "remaining_instalments": remaining, "remaining_due_today": due_now,
            "still_to_go": max(0.0, due_now - wealth),
            "funding_ratio": wealth / due_now if due_now > 1e-9 else None}


def family_totals(projections: dict) -> pd.DataFrame:
    """Totals across children (the app's Family tab): one row per child plus a total row."""
    rows = {}
    for name, pr in projections.items():
        plan = pr["plan"]
        if pr["mc"] is None:
            o = client_outcome(pr["historical"], "Strategy")
            rows[name] = {"contributions": o["contributions"], "wealth_t1": o["wealth_t1"],
                          "due": o["due"], "net": o["net"], "p_full": float(o["n_full"] == plan.n_inst)}
        else:
            run, s = pr["mc"]["runs"]["Strategy"], pr["mc"]["summary"]["Strategy"]
            rows[name] = {"contributions": float(plan.contrib.sum()), "wealth_t1": float(np.median(run.v_inst[:, 0])),
                          "due": float(np.median(run.inst_due.sum(1))),
                          "net": float(np.median(run.surplus - run.inst_short.sum(1))), "p_full": s["p_full"]}
    df = pd.DataFrame(rows).T
    if len(df):
        df.loc["Family total"] = df.sum()
        df.loc["Family total", "p_full"] = np.nan
    return df


# ==== NOTEBOOK SECTION 6C: PLANNING TOOLS ====
# 1. Cost of one academic year in Italy, as (euros, price month); cost_today() moves each figure to
# the latest prices with the HICP. Tuition: MUR-USTAT, average fee per paying student in 2024/25
# (state universities EUR 1,550; non-state, non-online EUR 8,537), plus about EUR 156 of regional
# tax and stamp duty. Living: UDU-Federconsumatori survey (2023 prices), average yearly spending of
# a student living at home (EUR 9,379) or away from home (EUR 17,498), less the average fee then
# paid (EUR 1,463, MUR-USTAT 2021/22). Years to a degree: AlmaLaurea 2026 report, graduates of
# three-year degrees in 2025 (only 60.1% graduated on time).
UNI_TUITION = {"public": (1_706.0, "2025-01"), "private": (8_693.0, "2025-01")}
UNI_LIVING = {"home": (7_916.0, "2023-06"), "away": (16_035.0, "2023-06")}
AVG_YEARS_TO_DEGREE = 4.0
UNI_TYPES = tuple(UNI_TUITION)

# 2. Economic states of the historical months (Jan 2010 to Oct 2026). Recessions: euro-area
# recessions dated by the CEPR-EABCN Euro Area Business Cycle Dating Committee, from the quarter
# after the peak to the trough quarter. High inflation: euro-area HICP inflation over the past
# 12 months of at least 4% (our threshold). Expansion: every other month.
RECESSIONS = (("2011-10", "2013-03"), ("2020-01", "2020-06"))
HIGH_INFLATION = 0.04
STATES = ("expansion", "recession", "high inflation")
STATE_WINDOW = 24   # months before the first instalment drawn from one state in a scenario

# 3. Contribution optimizer: confidence levels offered (share of paths that pay every instalment).
CONFIDENCE_LEVELS = (0.50, 0.80, 0.90, 0.95)


def price_level(data: MarketData, date) -> float:
    """HICP of the month of `date` (a month-end, or 'YYYY-MM')."""
    return float(data.hicp.loc[month_end(date)])


def cost_today(data: MarketData, amount: float, price_date, as_of=None) -> float:
    """An amount in euros of price_date at the latest prices, i.e. the HICP published by as_of
    (default the end of the data): x HICP(as_of - 1 month) / HICP(price_date)."""
    as_of = data.dates[-1] if as_of is None else month_end(as_of)
    return float(amount) * price_level(data, as_of - MONTH) / price_level(data, price_date)


def annual_cost(data: MarketData, uni_type: str = "public", away: bool = False, as_of=None) -> dict:
    """One academic year at today's prices: tuition for the type of university plus living costs."""
    if uni_type not in UNI_TUITION:
        raise ValueError(f"uni_type must be one of {UNI_TYPES}")
    tuition = cost_today(data, *UNI_TUITION[uni_type], as_of=as_of)
    living = cost_today(data, *UNI_LIVING["away" if away else "home"], as_of=as_of)
    return {"tuition": tuition, "living": living, "total": tuition + living}


def estimated_goal(data: MarketData, start_year: int, uni_type: str = "public", away: bool = False,
                   years: int = YEARS_OF_STUDY, as_of=None) -> float:
    """The goal in start-year euros (the engine's input): years x one year at today's prices,
    taken back to the start year with the HICP. The engine then indexes each instalment to the
    HICP, so each one equals a year at today's prices moved to its payment date with inflation."""
    as_of = data.dates[-1] if as_of is None else month_end(as_of)
    t0 = pd.Timestamp(year=int(start_year) - 1, month=12, day=31)
    year_today = annual_cost(data, uni_type, away, as_of)["total"]
    return int(years) * year_today * price_level(data, t0 - MONTH) / price_level(data, as_of - MONTH)


def economic_states(data: MarketData) -> pd.Series:
    """State of every month with returns (the bootstrap pool): 'recession' in CEPR recession
    months, else 'high inflation' if HICP inflation over the past 12 months is at least 4%, else
    'expansion'. (The first ten months lack 12 months of HICP history; inflation was low then.)"""
    idx = data.monthly.index[1:]
    yoy = (data.hicp / data.hicp.shift(12) - 1.0).reindex(idx).to_numpy()
    lab = np.where(yoy >= HIGH_INFLATION, "high inflation", "expansion").astype(object)
    for a, b in RECESSIONS:
        lab[(idx >= month_end(a)) & (idx <= month_end(b))] = "recession"
    return pd.Series(lab, index=idx, name="state")


def state_table(data: MarketData) -> pd.DataFrame:
    """Months, average annualised returns and inflation in each economic state."""
    st_ = economic_states(data)
    m = data.monthly.iloc[1:]
    rows = {}
    for s in STATES:
        x = m[st_.to_numpy() == s]
        rows[s] = {"months": len(x), **{f"{a}_ann": float((1.0 + x[f"r_{a}"]).prod() ** (12.0 / len(x)) - 1.0)
                                         for a in ASSETS},
                   "infl_ann": float((1.0 + x["infl"]).prod() ** (12.0 / len(x)) - 1.0)}
    return pd.DataFrame(rows).T


def contribution_for(cstar, confidence: float) -> float:
    """Contribution per date that pays every instalment on a share `confidence` of the paths:
    the matching percentile of the contributions needed (c*) across paths."""
    return float(np.percentile(np.asarray(cstar, float), 100.0 * confidence))


def success_curve(cstar, contributions) -> np.ndarray:
    """Probability of paying every instalment at each contribution level: the share of paths
    whose c* is at most that level (exact, since a path pays everything exactly when c >= c*)."""
    cs = np.sort(np.asarray(cstar, float))
    return np.searchsorted(cs, np.asarray(contributions, float), side="right") / len(cs)


def pause_contributions(plan: Plan, start, months: int) -> Plan:
    """What-if: no contributions for `months` months from the month of `start` (inclusive)."""
    m0 = _mnum(month_end(start))
    mn = np.array([_mnum(d) for d in plan.dates])
    mask = plan.contrib_mask & ~((mn >= m0) & (mn < m0 + int(months)))
    return dataclasses.replace(plan, contrib_mask=mask)


def extra_year(plan: Plan) -> Plan:
    """What-if: one more year of study, i.e. one more instalment of the same real size."""
    n = plan.n_inst
    return make_plan(plan.t0, plan.t(1), goal=plan.goal * (n + 1) / n, contribution=plan.contribution,
                     frequency=plan.frequency, profile=plan.profile, n_inst=n + 1)


def what_if(data: MarketData, plan: Plan, as_of=None, n_paths: int = MC_PATHS, seed: int = MC_SEED,
            rule: str = "annual", lock_fr: float = LOCK_FR, crash=None, pause=None, premium: float = 0.0,
            add_year: bool = False, state: str | None = None, state_window: int | None = STATE_WINDOW) -> dict:
    """Monte Carlo of a plan under what-if changes, on the same random draws as the base case, so
    the difference from the base case is the effect of the change and not sampling noise.
      crash = (date, fall): equity falls by `fall` that month on every path (on top of the draw);
      pause = (date, months): no contributions for that many months from that date;
      premium: university costs grow this much faster than the HICP each year after as_of;
      add_year: one more year of study (one more instalment of the same real size);
      state: the last state_window months before university come from that economic state."""
    if add_year:
        plan = extra_year(plan)
    if pause is not None:
        plan = pause_contributions(plan, *pause)
    return monte_carlo(data, plan, as_of=as_of, n_paths=n_paths, seed=seed, rule=rule, lock_fr=lock_fr,
                       premium=premium, state=state, state_window=state_window if state else None, crash=crash)


# ==== NOTEBOOK SECTION 6B: TESTS ====
def _perturbed(data: MarketData, cutoff, seed: int = 1) -> MarketData:
    """A copy of the data with every observation after `cutoff` changed (and the HICP from the
    cutoff month itself, which is not yet published at the cutoff date)."""
    rng = np.random.default_rng(seed)
    m = data.monthly
    cutoff = month_end(cutoff)
    after = m.index > cutoff
    prices = pd.DataFrame({a: m[f"p_{a}"] for a in ASSETS})
    prices.loc[after] = prices.loc[after].to_numpy() * rng.uniform(0.6, 1.4, size=(int(after.sum()), 3))
    rf = m["rf"].where(~after, m["rf"] + 0.01)
    sav = m["sav_rate"].where(~after, m["sav_rate"] + 3.0)
    hicp = data.hicp.where(data.hicp.index < cutoff, data.hicp * 1.25)
    return _assemble(prices, rf, sav, hicp, START, END, source="perturbed")


def run_all_tests(data: MarketData, verbose: bool = True) -> list:
    """Every Part 9 test, three consistency checks and five checks of the planning tools (years
    of study, dynamic option, optimizer, economic states, funding ratio and what-ifs). Raises
    AssertionError if any fails."""
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))
        if verbose:
            print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))

    kids = flagship_children()
    bts = [backtest_child(data, c, FLAGSHIP_START) for c in kids]

    # 1. weights sum to one and are never negative
    grid = np.arange(-36, 241) / 12.0
    w = np.concatenate([glide_weights(grid, p) for p in PROFILES])
    held = [bt.runs[n].w_end[0][bt.runs[n].V[0] > 1e-9] for bt in bts for n in bt.runs]
    ok_held = all(np.allclose(x.sum(1), 1.0, atol=1e-9) and x.min() >= -1e-12 for x in held)
    check("weights sum to 1 and none is negative",
          np.allclose(w.sum(1), 1.0, atol=1e-12) and w.min() >= 0 and ok_held,
          f"{len(w)} target mixes, {sum(len(x) for x in held)} held mixes")

    # 2. wealth accounting identity
    err = 0.0
    for bt in bts:
        for run in bt.runs.values():
            contrib = bt.plan.contrib
            rhs = np.r_[0.0, run.V[0, :-1]] + run.gains[0] + contrib - run.pout[0] - run.cost[0]
            err = max(err, float(np.abs(run.V[0] - rhs).max()))
            total = contrib.sum() + run.gains[0].sum() - run.cost[0].sum() - run.pout[0].sum()
            err = max(err, abs(total - run.V[0, -1]))
    check("final wealth = contributions + gains - costs - payouts (every month)", err < 1e-6, f"max error EUR {err:.2e}")

    # 3. glide-path boundaries
    ok = True
    for name, p in PROFILES.items():
        e_max, e_end = p["e_max"], p["e_end"]
        ok &= np.allclose(glide_weights([10, 15], name)[:, 0], e_max)
        ok &= np.allclose(glide_weights([0, -1], name), [e_end, 0.0, 1 - e_end])
        ok &= np.allclose(glide_weights(3.0, name), [glide_weights(3.0, name)[0], 1 - glide_weights(3.0, name)[0], 0.0])
        for b in (10.0, 3.0, 0.0):
            ok &= np.allclose(glide_weights(b - 1e-9, name), glide_weights(b + 1e-9, name), atol=1e-7)
    ok &= np.allclose(glide_weights(8.0, "Balanced"), [0.62, 0.38, 0.0])
    ok &= np.allclose(glide_weights(2.0, "Balanced"), [0.23, 0.77 * 2 / 3, 0.77 / 3])
    check("glide path: boundaries, continuity and table values", ok)

    # 4. rebalancing only in January
    ok = True
    for bt in bts:
        run = bt.runs["Strategy"]
        months = bt.plan.dates.month
        ok &= bool(np.all(months[run.rebal_traded[0] > 0] == REBALANCE_MONTH))
        changed = np.flatnonzero(np.abs(np.diff(bt.plan.targets, axis=0)).sum(1) > 0) + 1
        ok &= bool(np.all(months[changed] == REBALANCE_MONTH))
        ok &= bool(np.all(run.rebal_traded[0][(months == REBALANCE_MONTH) & (run.V[0] > 0)] > 0))
    check("rebalancing and target changes happen only in January", ok)

    # 5. instalment dates for every university start age
    ok = True
    for U in (17, 18, 19, 20):
        for age in (0, 3, 9):
            plan = child_plan(Child(age=age, uni_age=U), 2012)
            y1 = 2012 + U - age
            want = [month_end(f"{y}-09-01") for y in (y1, y1 + 1, y1 + 2)]
            ok &= [plan.t(j) for j in (1, 2, 3)] == want
            ok &= bool(np.all(plan.contrib_mask[plan.inst_idx[0]:] == 0))
    for bt in bts:
        paid_dates = bt.plan.dates[bt.runs["Strategy"].pout[0] > 0]
        ok &= list(paid_dates) == [bt.plan.t(j) for j in (1, 2, 3)]
    check("instalments fall in September of the years the child turns U, U+1, U+2 (U = 17-20)", ok)

    # 6. instalments use the HICP lagged by one month
    ok = True
    for bt in bts:
        plan = bt.plan
        base = data.hicp.loc[plan.t0 - MONTH]
        for j in (1, 2, 3):
            t = plan.t(j)
            want = plan.goal / 3.0 * data.hicp.loc[t - MONTH] / base
            ok &= abs(bt.runs["Strategy"].inst_due[0, j - 1] - want) < 1e-9
    check("instalment = goal/3 x HICP(t-1) / HICP(t0-1)", ok)

    # 7. every rebalancing splits exactly into a glide-path part and a drift part
    ok, n = True, 0
    for bt in bts:
        log = bt.runs["Strategy"].log
        for e_prev, e in zip([None] + log[:-1], log):
            n += 1
            ok &= np.allclose(e["w_new"] - e["w_pre"], (e["w_new"] - e["w_old"]) + (e["w_old"] - e["w_pre"]), atol=1e-15)
            ok &= np.allclose(e["w_new"], glide_weights(e["tau_m"] / 12.0, bt.plan.profile))
            prev = bt.plan.targets[0] if e_prev is None else e_prev["w_new"]
            ok &= np.allclose(e["w_old"], prev)
    check("each January change = glide-path part + market-drift part", ok, f"{n} rebalancings")

    # 8. no look-ahead
    cutoff = pd.Timestamp("2016-06-30")
    pdata = _perturbed(data, cutoff)
    ok = True
    for c, bt in zip(kids, bts):
        pbt = backtest_child(pdata, c, FLAGSHIP_START)
        keep = bt.plan.dates <= cutoff
        for name in bt.runs:
            a, b = bt.runs[name], pbt.runs[name]
            for attr in ("V", "cost", "traded", "pout", "gains"):
                ok &= np.array_equal(getattr(a, attr)[0][keep], getattr(b, attr)[0][keep])
            ok &= np.array_equal(a.w_end[0][keep], b.w_end[0][keep])
            ok &= np.array_equal(instalments_due(bt.plan, bt.hicp_lag)[keep], instalments_due(pbt.plan, pbt.hicp_lag)[keep])
        ok &= np.array_equal(bt.plan.targets, pbt.plan.targets)
        ok &= not np.array_equal(bt.runs["Strategy"].V[0], pbt.runs["Strategy"].V[0])
    check("no look-ahead: changing all data after Jun 2016 leaves everything up to Jun 2016 unchanged", ok)

    # 9. fixed Monte Carlo seed
    a = stationary_bootstrap_indices(202, 50, 120, seed=MC_SEED)
    b = stationary_bootstrap_indices(202, 50, 120, seed=MC_SEED)
    c = stationary_bootstrap_indices(202, 50, 120, seed=MC_SEED + 1)
    plan = make_plan(data.dates[-1], "2036-09-30")
    m1 = monte_carlo(data, plan, n_paths=200)["runs"]["Strategy"].V
    m2 = monte_carlo(data, plan, n_paths=200)["runs"]["Strategy"].V
    check("fixed seed: identical Monte Carlo paths on every run", np.array_equal(a, b) and not np.array_equal(a, c)
          and np.array_equal(m1, m2))

    # 10. the contribution needed funds the goal exactly
    bt = bts[0]
    m = data.monthly.reindex(bt.plan.dates)
    R, due = m[RET_COLS].to_numpy()[1:], instalments_due(bt.plan, bt.hicp_lag)
    cstar = float(contribution_needed(bt.plan, R, due)[0])
    run = simulate(dataclasses.replace(bt.plan, contribution=cstar), R, due)
    check("contribution needed: paying c* funds all 3 instalments with zero surplus",
          run.n_full[0] == 3 and abs(run.surplus[0]) < 1e-6, f"c* = EUR {cstar:.2f}, surplus {run.surplus[0]:.1e}")

    # 11. costs are exactly 0.10% of traded value
    err = max(float(np.abs(run_.cost[0] - run_.tc * run_.traded[0]).max()) for bt in bts for run_ in bt.runs.values())
    check("every cost = tc x traded value", err < 1e-9, f"max error EUR {err:.1e}")

    # 12. time-weighted returns ignore the size of the cash flows
    big = Child("big", age=6, goal=60_000.0, contribution=400.0)
    bt2 = backtest_child(data, big, FLAGSHIP_START)
    check("TWR unchanged when contributions and goal are doubled",
          np.allclose(bt2.runs["Strategy"].twr[0], bts[0].runs["Strategy"].twr[0], atol=1e-12, equal_nan=True))

    # 13. years of study: N instalments in September of U, ..., U+N-1, each goal/N x HICP ratio,
    #     and c* still funds them all exactly
    ok = True
    for n in (1, 4, 5):
        c4 = dataclasses.replace(kids[0], years=n, goal=10_000.0 * n)
        bt4 = backtest_child(data, c4, FLAGSHIP_START)
        p4 = bt4.plan
        ok &= [p4.t(j) for j in range(1, n + 1)] == [month_end(f"{2022 + j}-09-01") for j in range(n)]
        base = data.hicp.loc[p4.t0 - MONTH]
        ok &= np.allclose(bt4.runs["Strategy"].inst_due[0],
                          [p4.goal / n * data.hicp.loc[p4.t(j) - MONTH] / base for j in range(1, n + 1)], atol=1e-9)
        m4 = data.monthly.reindex(p4.dates)
        R4, due4 = m4[RET_COLS].to_numpy()[1:], instalments_due(p4, bt4.hicp_lag)
        c4s = float(contribution_needed(p4, R4, due4)[0])
        r4 = simulate(dataclasses.replace(p4, contribution=c4s), R4, due4)
        ok &= bool(r4.n_full[0] == n) and abs(r4.surplus[0]) < 1e-6
    check("years of study: N instalments on the right dates, and c* funds all N exactly (N = 1, 4, 5)", ok)

    # 14. dynamic glide path: never more equity than the static path, locks only in January before
    #     university when the funding ratio reaches the level, identical to static if it never does
    ok, n_lock = True, 0
    for c, bt in zip(kids, bts):
        req = required_capital(bt.plan, bt.hicp_lag)
        for lf in (0.9, 1.0, LOCK_FR):
            dyn = backtest_child(data, c, FLAGSHIP_START, rule="dynamic", lock_fr=lf).runs["Strategy"]
            ok &= bool(np.all(dyn.targets[:, 0] <= bt.plan.targets[:, 0] + 1e-12))
            la = int(dyn.locked_at[0])
            for e in dyn.log:
                k = int(bt.plan.dates.get_loc(e["date"]))
                ok &= abs(e["funding_ratio"] - (dyn.V[0, k - 1] + dyn.gains[0, k]) / req[k]) < 1e-9
                ok &= e["locked"] == (k == la)
                if la < 0 or k < la:
                    ok &= e["tau_m"] <= 0 or e["funding_ratio"] < lf
            if la >= 0:
                n_lock += 1
                e = next(x for x in dyn.log if x["locked"])
                ok &= e["date"].month == REBALANCE_MONTH and e["tau_m"] > 0 and e["funding_ratio"] >= lf
                ok &= np.allclose(dyn.targets[la:], glide_weights(0.0, bt.plan.profile))
                ok &= np.array_equal(dyn.V[0, :la], bt.runs["Strategy"].V[0, :la])
        never = backtest_child(data, c, FLAGSHIP_START, rule="dynamic", lock_fr=np.inf).runs["Strategy"]
        ok &= np.array_equal(never.V, bt.runs["Strategy"].V) and int(never.locked_at[0]) == -1
    check("dynamic option: never more equity than the glide path, locks only in January at the level",
          ok and n_lock > 0, f"{n_lock} lock-ins checked")

    # 15. optimizer: on every path, paying c pays all instalments exactly when c >= c*
    plan = make_plan(data.dates[-1], "2038-09-30", goal=30_000.0, contribution=200.0)
    mc = monte_carlo(data, plan, n_paths=300)
    cs = mc["cstar"]["Strategy"]
    c80 = contribution_for(cs, 0.8)
    paths = mc["paths"]
    run80 = simulate(dataclasses.replace(plan, contribution=c80), paths.R, mc["due"])
    ok = np.array_equal(run80.fully_funded, cs <= c80) and abs(success_curve(cs, [c80])[0] - run80.fully_funded.mean()) < 1e-12
    hi = simulate(dataclasses.replace(plan, contribution=float(cs.max()) * (1 + 1e-9)), paths.R, mc["due"])
    ok &= bool(hi.fully_funded.all()) and run80.fully_funded.mean() >= 0.8
    check("optimizer: paying c funds every instalment on exactly the paths with c* <= c", ok,
          f"c(80%) = EUR {c80:.2f}, success {run80.fully_funded.mean():.1%}")

    # 16. economic states: each month has one state; a state scenario draws its window months only
    #     from that state's months and leaves every other month as in the plain bootstrap
    states = economic_states(data)
    ok = set(states.unique()) <= set(STATES) and len(states) == len(data.monthly) - 1
    ok &= int((states == "recession").sum()) == sum(_mnum(month_end(b)) - _mnum(month_end(a)) + 1 for a, b in RECESSIONS)
    base_p = scenario_paths(data, plan, n_paths=100)
    pool = data.monthly.iloc[1:][RET_COLS].to_numpy()
    for s in STATES:
        sp = scenario_paths(data, plan, n_paths=100, state=s, state_window=STATE_WINDOW)
        win = (plan.tau_m[1:] >= 0) & (plan.tau_m[1:] < STATE_WINDOW)
        members = pool[states.to_numpy() == s]
        rows = sp.R[:, win].reshape(-1, 3)
        ok &= bool(np.all((np.abs(rows[:, None, :] - members[None]).max(2) < 1e-15).any(1)))
        ok &= np.array_equal(sp.R[:, ~win], base_p.R[:, ~win])
    check("economic states: window months drawn only from the state, other months unchanged", ok,
          ", ".join(f"{s} {int((states == s).sum())} months" for s in STATES))

    # 17. funding ratio and required capital; what-ifs change only what they should
    bt = bts[0]
    req = required_capital(bt.plan, bt.hicp_lag)
    i = bt.plan.inst_idx
    hl = bt.hicp_lag
    ok = np.allclose(req[i - 1], bt.plan.goal / 3 * (3 - np.arange(3)) * hl[i - 1] / hl[0]) and req[-1] == 0.0
    ok &= np.allclose(req[i] + instalments_due(bt.plan, hl)[i], bt.plan.goal / 3 * (3 - np.arange(3)) * hl[i] / hl[0])
    pl3 = make_plan(data.dates[-1], "2036-09-30")
    p3 = scenario_paths(data, pl3, n_paths=50)
    p4 = scenario_paths(data, extra_year(pl3), n_paths=50)
    ok &= np.array_equal(p3.R, p4.R[:, :pl3.T])
    base_mc = monte_carlo(data, pl3, n_paths=50)
    prem = what_if(data, pl3, n_paths=50, premium=0.0)
    ok &= np.array_equal(base_mc["runs"]["Strategy"].V, prem["runs"]["Strategy"].V)
    prem = what_if(data, pl3, n_paths=50, premium=0.02)
    i3 = pl3.inst_idx
    ok &= bool(np.all(prem["due"][:, i3] > base_mc["due"][:, i3]))
    paused = what_if(data, pl3, n_paths=50, pause=("2028-01-31", 12))
    ok &= float(paused["plan"].contrib.sum()) == float(pl3.contrib.sum()) - 12 * pl3.contribution
    check("required capital falls by each instalment paid; what-ifs share the base draws", ok)

    failed = [r[0] for r in results if not r[1]]
    assert not failed, f"failed tests: {failed}"
    return results
