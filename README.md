# Education Savings Portfolio for Parents

A Streamlit app for parents in the euro area who save a fixed amount for each child's university. Each child has a separate portfolio that invests in three euro-listed UCITS ETFs and follows a glide path: it holds mostly shares while university is far away, then moves into bonds and finally into cash as the first instalment approaches. The app shows how the plan would have done in real markets from 2010 to October 2026 and, for plans that run past October 2026, what could happen next in 5,000 hypothetical scenarios.

Group project for 2270 Financial Modeling, Nova SBE (group AH, 2026).

- **App:** https://fm2270-education-savings.streamlit.app
- **Source code:** https://github.com/virginiacarini/fm2270-education-savings

![The app: one tab per child, with the payout schedule, the allocation changes, charts and statistics](assets/screenshot.png)

## What the app shows

**Inputs (sidebar).** Start year of saving (2010 to 2026), contribution frequency (monthly, quarterly or annual), risk level (Cautious, Balanced or Ambitious, each with a one-line description) and one to four children. For each child: age in the start year, university start age (17 to 20), the total goal in start-year euros and the contribution. Trading costs (0.10% of each trade), the January rebalancing and the three instalments are fixed and explained on the page.

**One tab per child**, in this order:
- a bar showing which part of the plan uses real market data (up to October 2026) and which part comes from scenarios;
- a strip with the time left to the first instalment and the amount still missing, measured at the last month with data;
- four cards: wealth at the first instalment, instalments paid in full (or the chance of paying all three), the contribution needed and whether the goal is reached;
- the payout schedule, with a green or red mark for each instalment already paid;
- the allocation changes at every January rebalancing, with the planned glide-path change separated from market drift;
- charts: growth of the strategy against the three benchmarks, the investment mix (a donut of the current target mix and the target and actual weights over time) and the Monte Carlo fan chart, always labelled as hypothetical scenarios;
- three tables (return, risk, comparison with the 60/40 benchmark), each followed by a plain-English explanation.

**Family tab.** Totals across the children, from `engine.family_totals`.

**Below the tabs.** The price history of the three ETFs, how the strategy works, what each statistic means, the limitations, two CSV downloads and a reproducibility check.

The default inputs are the flagship case of the notebook and the prospectus: two children aged 6 and 4 in 2010, Balanced, EUR 200 a month each, a goal of EUR 30,000 each in 2010 euros, university at 18. With them the app shows, for Child 1, a compound return of 6.4% a year, volatility 5.9%, Sharpe ratio 1.02, alpha 1.0%, beta 0.67, information ratio −0.39, maximum drawdown −9.8%, all three instalments paid and EUR 5,085 left over, and a contribution needed of EUR 178 a month; for Child 2, 6.5% a year, EUR 14,875 left over and EUR 149 a month.

## Run it on your computer

You need Python 3.11 (the pinned versions were tested with Python 3.11.14).

```bash
git clone https://github.com/virginiacarini/fm2270-education-savings.git
cd fm2270-education-savings
python3.11 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The first load downloads the data (about 10 seconds); after that everything is cached.

## How app.py, engine.py and the notebook fit together

- **`engine.py` holds all the financial logic:** data download, glide path, contributions, rebalancing, costs, instalments, the allocation-change messages, performance statistics, the contribution needed, the Monte Carlo simulation and the tests. It never imports Streamlit.
- **The notebook** (`FM2270_Group_AH_Education_Savings.ipynb`, submitted with the prospectus) writes the identical `engine.py` piece by piece with `%%writefile`, runs it on live data and saves every number of the prospectus. It also writes the two files in `data/`.
- **`app.py`** imports `engine.py` and adds only the inputs, the caching, the formatting and the charts. It calls the same engine functions as the notebook (`project_child`, `summary_table`, `allocation_log`, `status_at`, `monte_carlo`, `mc_fan`, `family_totals`, `reproducibility_metrics`), with the same settings, so the two always agree.

## Reproducibility check

The "Reproducibility check" expander at the bottom of the page shows the engine version, the SHA-256 hash of `engine.py` (first 16 characters), the fingerprint of the data and the flagship results computed by `engine.reproducibility_metrics`. It compares them with `data/reproducibility.json`, saved by the notebook, and shows a green tick when everything is identical, or lists each difference.

- If Yahoo Finance revises past prices after the notebook was run, the live download can return slightly different data: the fingerprint and the metrics then differ, and the expander says so. The snapshot in `data/snapshot_monthly.csv` reproduces the notebook's data exactly.
- Any change to `engine.py` changes its hash. After editing it, re-run the notebook and copy the new `reproducibility.json` and `snapshot_monthly.csv` into `data/`.

## Data

| Series | Source | Use |
|---|---|---|
| IWDA.AS, SXRP.DE, XEON.DE | Yahoo Finance through yfinance (adjusted closes, month-ends) | Asset returns |
| EONIA to 30 Sep 2019, then €STR | ECB Data Portal: `EON/D.EONIA_TO.RATE`, `EST/B.EU000A2X2A25.WT` | Risk-free rate |
| Euro-area HICP | ECB Data Portal: `HICP/M.U2.N.000000.4D0.INX` | Inflation-linked instalments, real returns |
| Household savings-deposit rate | ECB Data Portal: `MIR/M.U2.B.L23.D.R.A.2250.EUR.N` (last month used: September 2026) | B2, the savings-account benchmark |

The sample is fixed in `engine.py`: month-end prices from 31 December 2009 to 31 October 2026, 202 monthly returns. The app downloads the data live and caches them for six hours. If the download fails, or takes longer than 75 seconds, it uses `data/snapshot_monthly.csv` (the same monthly data, saved by the notebook) and shows a banner saying so.

## Monte Carlo

A stationary block bootstrap of the 202 historical months (blocks of 12 months on average, 5,000 paths, fixed seed 2270), run through the same engine as the backtest. Each path draws the same months for the three ETFs, inflation, the savings rate and the risk-free rate.

- For a plan that runs past October 2026, the history up to October 2026 is real, and the scenarios continue from the portfolio actually held at that date.
- For a plan that lies entirely in the past, the section is called "What else could have happened": the plan is re-run from its start on the scenarios, and the real history is drawn on top with its percentile, as in the notebook.

The results are hypothetical scenarios, not forecasts. The bootstrap replays 2010 to 2026, a strong period for shares, so it may be optimistic; the notebook adds a variant with a lower equity return.

The scenario paths take about 80 MB per child, so the app keeps only their summaries in its cache (under 2 MB for four children) and runs one simulation at a time; this keeps the app well inside the memory of Streamlit Community Cloud.

## CSV downloads

- **Summary:** one row per child with the inputs, the strategy's statistics, the outcome (or the Monte Carlo results), the contribution needed, the engine hash and the data fingerprint.
- **Monthly detail:** one row per child and month-end with the contribution, the instalment due, the value and the monthly return of the strategy and of each benchmark, the risk-free rate, inflation, the target and actual weights, and the 10th, 50th and 90th percentiles of the scenarios. It is enough to recompute the Sharpe ratio or beta of any year in a spreadsheet.

## Files

```
app.py                       the Streamlit app
engine.py                    all the financial logic (identical to the notebook's)
requirements.txt             pinned package versions
.streamlit/config.toml       theme
data/snapshot_monthly.csv    data snapshot, used only if the live download fails
data/reproducibility.json    flagship results, engine hash and data fingerprint saved by the notebook
assets/screenshot.png        screenshot for this page
DEPLOY.md                    how to deploy the app on Streamlit Community Cloud
```

## Limitations

No taxes are included. Past performance does not guarantee future results. Monte Carlo results are scenarios, not predictions. Each child has a separate portfolio, a simplification of how a family may really save. Trades are assumed at month-end closing prices with a flat cost of 0.10%. This is a course project, not investment advice.
