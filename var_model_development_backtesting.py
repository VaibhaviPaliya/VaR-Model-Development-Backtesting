#!/usr/bin/env python3
"""
VaR Model Development & Backtesting
===================================
Market-risk project on a Nifty large-cap equity portfolio.

What it does
------------
1. Loads daily prices (Kaggle: rohanrao/nifty50-stock-market-data) and builds
   a fixed-weight portfolio of Nifty 50 constituents.
2. Computes 1-day Value-at-Risk (VaR) and Expected Shortfall (ES) at 95% / 99% with
      - Historical simulation
      - Parametric (variance-covariance, normal)
      - Monte Carlo (correlated normal or Student-t, via Cholesky)
3. Backtests all three models on a rolling window:
      - Kupiec POF test (unconditional coverage)
      - Christoffersen independence + conditional coverage tests
      - Basel traffic-light zone (99%, last 250 days)
      - ES backtest ratio (realised tail loss / predicted ES on breach days)
4. Stress testing:
      - Historical scenario replay (GFC 2008, Taper Tantrum 2013, COVID 2020)
      - Hypothetical sector-shock scenarios
      - Stressed VaR/ES (volatility scaled up, correlations pushed towards 1)
5. Saves tables (CSV) and charts (PNG) to the output folder.

Usage
-----
    # real data (folder containing RELIANCE.csv, HDFCBANK.csv, ...)
    python var_model_development_backtesting.py --data-dir ./nifty50-stock-market-data

    # no data yet? run on synthetic data to test the pipeline
    python var_model_development_backtesting.py --synthetic

Requirements: numpy, pandas, scipy, matplotlib
"""

import argparse
import os
import warnings

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------- #
# 1. CONFIGURATION
# --------------------------------------------------------------------------- #
# ticker: (weight, sector). Weights must sum to 1. Edit freely.
PORTFOLIO = {
    "RELIANCE":   (0.12, "Energy"),
    "HDFCBANK":   (0.12, "Financials"),
    "ICICIBANK":  (0.10, "Financials"),
    "INFY":       (0.10, "IT"),
    "TCS":        (0.10, "IT"),
    "ITC":        (0.08, "FMCG"),
    "HINDUNILVR": (0.08, "FMCG"),
    "LT":         (0.08, "Infra"),
    "SBIN":       (0.08, "Financials"),
    "BHARTIARTL": (0.07, "Telecom"),
    "MARUTI":     (0.07, "Auto"),
}

CONF_LEVELS = (0.95, 0.99)

HIST_SCENARIOS = {
    "GFC (12-Sep-2008 to 27-Oct-2008)":          ("2008-09-12", "2008-10-27"),
    "Taper tantrum (22-May-2013 to 28-Aug-2013)": ("2013-05-22", "2013-08-28"),
    "COVID crash (20-Feb-2020 to 23-Mar-2020)":   ("2020-02-20", "2020-03-23"),
}

# Illustrative hypothetical shocks (assumptions, not calibrated forecasts)
SECTOR_SHOCKS = {
    "Global risk-off + FPI outflow": {
        "Financials": -0.22, "IT": -0.10, "Energy": -0.15, "FMCG": -0.07,
        "Infra": -0.20, "Telecom": -0.12, "Auto": -0.20},
    "Banking / credit event": {
        "Financials": -0.35, "IT": -0.05, "Energy": -0.10, "FMCG": -0.05,
        "Infra": -0.18, "Telecom": -0.10, "Auto": -0.15},
    "Rupee depreciation + oil spike": {
        "Financials": -0.12, "IT": 0.08, "Energy": -0.10, "FMCG": -0.08,
        "Infra": -0.12, "Telecom": -0.10, "Auto": -0.18},
}


# --------------------------------------------------------------------------- #
# 2. DATA
# --------------------------------------------------------------------------- #
def load_returns(data_dir, tickers, ret_method="prevclose", jump_cut=0.25):
    """Daily simple returns for each ticker from the Kaggle per-stock CSVs.

    ret_method='prevclose' uses Close / 'Prev Close' - 1. In NSE bhavcopy-style data
    'Prev Close' is the exchange's corporate-action-adjusted previous close, which
    protects against unadjusted split/bonus jumps. Falls back to Close.pct_change().
    A jump guard drops any date where a stock moves more than `jump_cut` (likely
    a leftover corporate action) and prints what it removed.
    """
    series = {}
    for t in tickers:
        path = os.path.join(data_dir, f"{t}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found. Check --data-dir / ticker names.")
        df = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date")
        df = df.drop_duplicates("Date", keep="last").set_index("Date")
        if ret_method == "prevclose" and "Prev Close" in df.columns:
            r = df["Close"] / df["Prev Close"] - 1.0
        else:
            r = df["Close"].pct_change()
        series[t] = r
    R = pd.concat(series, axis=1).dropna()

    jumps = (R.abs() > jump_cut).any(axis=1)
    if jumps.any():
        print(f"[data] Dropping {jumps.sum()} dates with |return| > {jump_cut:.0%} "
              f"(probable corporate actions): {[d.strftime('%Y-%m-%d') for d in R.index[jumps]]}")
        R = R[~jumps]
    return R


def make_synthetic_returns(tickers, seed=7):
    """Fat-tailed, correlated, volatility-clustered fake returns (pipeline testing only)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2006-01-02", "2021-04-30")
    n, k = len(dates), len(tickers)
    vol = np.ones(n)
    drift = np.zeros(n)
    for a, b in [v for v in HIST_SCENARIOS.values()] + [("2008-01-01", "2009-03-31")]:
        m = (dates >= a) & (dates <= b)
        vol[m] = 2.8
        drift[m] = -0.004
    beta = rng.uniform(0.7, 1.3, k)
    mkt = (rng.standard_t(5, n) * np.sqrt(3 / 5) * 0.008 + drift) * vol
    idio = rng.standard_t(5, (n, k)) * np.sqrt(3 / 5) * 0.009 * vol[:, None]
    return pd.DataFrame(mkt[:, None] * beta + idio, index=dates, columns=tickers)


# --------------------------------------------------------------------------- #
# 3. VaR / ES ENGINES  (all figures are positive LOSSES, as fractions of value)
# --------------------------------------------------------------------------- #
def tail_stats(losses, c):
    """Empirical VaR (c-quantile of losses) and ES (mean loss at/beyond VaR)."""
    var = np.quantile(losses, c)
    es = losses[losses >= var].mean()
    return var, es


def historical_var_es(port_returns, c):
    return tail_stats(-np.asarray(port_returns), c)


def parametric_var_es(w, cov, c, mu=None):
    """Normal variance-covariance VaR/ES. mu defaults to 0 (standard for 1-day)."""
    mu_p = 0.0 if mu is None else float(w @ mu)
    sigma_p = np.sqrt(w @ cov @ w)
    z = stats.norm.ppf(c)
    var = -mu_p + sigma_p * z
    es = -mu_p + sigma_p * stats.norm.pdf(z) / (1 - c)
    return var, es


def _chol(cov):
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        return np.linalg.cholesky(cov + 1e-10 * np.eye(len(cov)))


class MonteCarlo:
    """Monte Carlo engine with common random numbers (stable across rolling days).

    dist='normal' : multivariate normal.
    dist='t'      : multivariate Student-t (df degrees of freedom), rescaled so the
                    covariance matches the input -> fatter tails, same volatility.
    Portfolio return = w' L z, so we only need the vector L'w (fast).
    """

    def __init__(self, k, n_sims=100_000, dist="normal", df=5, seed=42):
        rng = np.random.default_rng(seed)
        self.Z = rng.standard_normal((n_sims, k))
        self.dist, self.df = dist, df
        self.scale = (np.sqrt((df - 2) / df) / np.sqrt(rng.chisquare(df, n_sims) / df)
                      if dist == "t" else np.ones(n_sims))

    def var_es(self, w, cov, c, mu=None):
        L = _chol(cov)
        sim = (self.Z @ (L.T @ w)) * self.scale
        if mu is not None:
            sim = sim + float(w @ mu)
        return tail_stats(-sim, c)


# --------------------------------------------------------------------------- #
# 4. ROLLING BACKTEST
# --------------------------------------------------------------------------- #
def rolling_backtest(R, w, window, confs, mc):
    """Re-estimate each model every day on the previous `window` days and forecast
    the next day's VaR/ES (no look-ahead)."""
    Rv = R.values
    port = Rv @ w
    rows = []
    for t in range(window, len(R)):
        win, pw = Rv[t - window:t], port[t - window:t]
        cov = np.cov(win, rowvar=False)
        row = {"date": R.index[t], "realised_loss": -port[t]}
        for c in confs:
            tag = int(round(c * 100))
            for name, (v, e) in {
                "Historical": historical_var_es(pw, c),
                "Parametric": parametric_var_es(w, cov, c),
                "MonteCarlo": mc.var_es(w, cov, c),
            }.items():
                row[f"{name}_VaR{tag}"] = v
                row[f"{name}_ES{tag}"] = e
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


# --------------------------------------------------------------------------- #
# 5. BACKTEST TESTS
# --------------------------------------------------------------------------- #
def _ll(p, k, n_minus_k):
    """Bernoulli log-likelihood, safe at p = 0 or 1."""
    return xlogy(n_minus_k, 1 - p) + xlogy(k, p)


def kupiec_pof(exceptions, c):
    """Kupiec (1995) proportion-of-failures test. H0: exception rate = 1 - c."""
    T, x, p = len(exceptions), int(exceptions.sum()), 1 - c
    pi = x / T
    lr = -2 * (_ll(p, x, T - x) - _ll(pi, x, T - x))
    return lr, 1 - stats.chi2.cdf(lr, 1)


def christoffersen_independence(exceptions):
    """Christoffersen (1998) test that exceptions are not clustered."""
    e = np.asarray(exceptions, dtype=int)
    prev, curr = e[:-1], e[1:]
    n00 = np.sum((prev == 0) & (curr == 0))
    n01 = np.sum((prev == 0) & (curr == 1))
    n10 = np.sum((prev == 1) & (curr == 0))
    n11 = np.sum((prev == 1) & (curr == 1))
    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll_h0 = _ll(pi, n01 + n11, n00 + n10)
    ll_h1 = _ll(pi01, n01, n00) + _ll(pi11, n11, n10)
    lr = -2 * (ll_h0 - ll_h1)
    return lr, 1 - stats.chi2.cdf(lr, 1)


def basel_zone(n_exc_250):
    return "Green" if n_exc_250 <= 4 else ("Yellow" if n_exc_250 <= 9 else "Red")


def evaluate_backtest(bt, confs):
    rows = []
    for c in confs:
        tag = int(round(c * 100))
        for m in ("Historical", "Parametric", "MonteCarlo"):
            var, es = bt[f"{m}_VaR{tag}"], bt[f"{m}_ES{tag}"]
            exc = (bt["realised_loss"] > var).values
            T, x = len(exc), int(exc.sum())
            lr_uc, p_uc = kupiec_pof(exc, c)
            lr_ind, p_ind = christoffersen_independence(exc)
            lr_cc = lr_uc + lr_ind
            p_cc = 1 - stats.chi2.cdf(lr_cc, 2)
            es_ratio = (bt["realised_loss"][exc].mean() / es[exc].mean()) if x else np.nan
            rows.append({
                "Confidence": f"{tag}%", "Model": m, "Obs": T, "Exceptions": x,
                "Expected": round(T * (1 - c), 1), "Exception rate": x / T,
                "Kupiec LR": lr_uc, "Kupiec p": p_uc,
                "Kupiec result": "PASS" if p_uc > 0.05 else "REJECT",
                "Christoffersen ind. p": p_ind, "Cond. coverage p": p_cc,
                "ES ratio (real/pred)": es_ratio,
                "Basel zone (last 250d)": basel_zone(int(exc[-250:].sum())) if c == 0.99 else "n/a",
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 6. STRESS TESTING
# --------------------------------------------------------------------------- #
def historical_stress(R, w, value):
    rows = []
    for name, (a, b) in HIST_SCENARIOS.items():
        sl = R.loc[a:b]
        if sl.empty:
            continue
        cum = (1 + sl).prod() - 1                     # buy-and-hold per stock
        pnl = float(w @ cum.values)
        rows.append({"Scenario": name, "Type": "Historical replay",
                     "Portfolio return": pnl, "P&L (INR)": pnl * value})
    return rows


def hypothetical_stress(w, tickers, value):
    sectors = [PORTFOLIO[t][1] for t in tickers]
    rows = []
    for name, shocks in SECTOR_SHOCKS.items():
        s = np.array([shocks[sec] for sec in sectors])
        pnl = float(w @ s)
        rows.append({"Scenario": name, "Type": "Hypothetical sector shock",
                     "Portfolio return": pnl, "P&L (INR)": pnl * value})
    return rows


def stressed_var_es(w, cov, c, mc_t, vol_mult=2.0, stress_corr=0.85):
    """Scale vols by `vol_mult` and set all pairwise correlations to `stress_corr`."""
    sd = np.sqrt(np.diag(cov)) * vol_mult
    k = len(sd)
    corr = np.full((k, k), stress_corr)
    np.fill_diagonal(corr, 1.0)
    scov = corr * np.outer(sd, sd)
    return parametric_var_es(w, scov, c), mc_t.var_es(w, scov, c)


# --------------------------------------------------------------------------- #
# 7. PLOTS
# --------------------------------------------------------------------------- #
def plot_distribution(port, point, out):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(port * 100, bins=120, density=True, alpha=0.6, color="#4c72b0")
    colors = {"Historical": "#c44e52", "Parametric": "#55a868", "MonteCarlo": "#8172b2"}
    for m, col in colors.items():
        ax.axvline(-point.loc[(m, 0.99), "VaR"] * 100, color=col, ls="--", label=f"{m} VaR 99%")
    ax.set_title("Portfolio daily return distribution with 99% VaR (1-day)")
    ax.set_xlabel("Daily return (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "return_distribution_var.png"), dpi=140)
    plt.close(fig)


def plot_backtest(bt, c, out):
    tag = int(round(c * 100))
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for ax, m in zip(axes, ("Historical", "Parametric", "MonteCarlo")):
        var = bt[f"{m}_VaR{tag}"]
        exc = bt["realised_loss"] > var
        ax.plot(bt.index, -bt["realised_loss"] * 100, lw=0.6, color="grey", label="Daily return")
        ax.plot(bt.index, -var * 100, color="#c44e52", lw=1.2, label=f"-VaR {tag}%")
        ax.scatter(bt.index[exc], -bt["realised_loss"][exc] * 100, color="black", s=14,
                   zorder=3, label=f"Exceptions ({exc.sum()})")
        ax.set_title(f"{m} VaR {tag}%")
        ax.set_ylabel("%")
        ax.legend(loc="lower left", ncol=3)
    fig.suptitle(f"Rolling backtest - {tag}% 1-day VaR", y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"backtest_var{tag}.png"), dpi=140)
    plt.close(fig)


def plot_stress(stress_df, out):
    d = stress_df.sort_values("Portfolio return")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(d["Scenario"], d["Portfolio return"] * 100,
            color=["#c44e52" if v < 0 else "#55a868" for v in d["Portfolio return"]])
    ax.set_xlabel("Portfolio return (%)")
    ax.set_title("Stress test results")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "stress_tests.png"), dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 8. MAIN
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="VaR Model Development & Backtesting")
    ap.add_argument("--data-dir", default="./nifty50-stock-market-data")
    ap.add_argument("--synthetic", action="store_true", help="use synthetic data")
    ap.add_argument("--out", default="./var_outputs")
    ap.add_argument("--window", type=int, default=500, help="rolling estimation window (days)")
    ap.add_argument("--start-date", default=None, help="e.g. 2005-01-01")
    ap.add_argument("--value", type=float, default=10_000_000, help="portfolio value in INR")
    ap.add_argument("--mc-sims", type=int, default=100_000, help="sims for point-in-time VaR")
    ap.add_argument("--bt-sims", type=int, default=10_000, help="sims per day in backtest")
    ap.add_argument("--mc-dist", choices=["normal", "t"], default="normal")
    ap.add_argument("--t-df", type=int, default=5)
    ap.add_argument("--ret-method", choices=["prevclose", "close"], default="prevclose")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tickers = list(PORTFOLIO)
    w = np.array([PORTFOLIO[t][0] for t in tickers])
    assert abs(w.sum() - 1) < 1e-9, "weights must sum to 1"

    # ---- data
    if args.synthetic:
        print("[data] Using SYNTHETIC data (pipeline test only - not real market results)")
        R = make_synthetic_returns(tickers)
    else:
        R = load_returns(args.data_dir, tickers, args.ret_method)[tickers]
    if args.start_date:
        R = R.loc[args.start_date:]
    port = R.values @ w
    print(f"[data] {R.index[0].date()} -> {R.index[-1].date()}  ({len(R)} days, {len(tickers)} stocks)")

    # ---- point-in-time VaR / ES (latest `window` days)
    last = R.values[-args.window:]
    cov_now = np.cov(last, rowvar=False)
    mc_point = MonteCarlo(len(tickers), args.mc_sims, args.mc_dist, args.t_df)
    point = {}
    for c in CONF_LEVELS:
        for name, (v, e) in {
            "Historical": historical_var_es(port[-args.window:], c),
            "Parametric": parametric_var_es(w, cov_now, c),
            "MonteCarlo": mc_point.var_es(w, cov_now, c),
        }.items():
            point[(name, c)] = {"VaR": v, "ES": e}
    point = pd.DataFrame(point).T
    point.index.names = ["Model", "Confidence"]
    summary = point.copy()
    summary["VaR (INR)"] = summary["VaR"] * args.value
    summary["ES (INR)"] = summary["ES"] * args.value
    pd.set_option("display.float_format", lambda x: f"{x:,.4f}" if abs(x) < 10 else f"{x:,.0f}")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print(f"\n=== 1-day VaR / ES  (last {args.window} days, portfolio INR {args.value:,.0f}, "
          f"MC dist = {args.mc_dist}) ===")
    print(summary)
    summary.to_csv(os.path.join(args.out, "var_es_summary.csv"))

    # ---- rolling backtest
    print("\n[backtest] rolling re-estimation ... this can take a minute")
    mc_bt = MonteCarlo(len(tickers), args.bt_sims, args.mc_dist, args.t_df, seed=1)
    bt = rolling_backtest(R, w, args.window, CONF_LEVELS, mc_bt)
    bt.to_csv(os.path.join(args.out, "backtest_series.csv"))
    res = evaluate_backtest(bt, CONF_LEVELS)
    print("\n=== Backtest results (Kupiec POF, Christoffersen, ES ratio) ===")
    print(res.to_string(index=False))
    res.to_csv(os.path.join(args.out, "backtest_tests.csv"), index=False)

    # ---- stress
    rows = historical_stress(R, w, args.value) + hypothetical_stress(w, tickers, args.value)
    mc_t = MonteCarlo(len(tickers), args.mc_sims, "t", args.t_df, seed=3)
    for c in CONF_LEVELS:
        (pv, pe), (mv, me) = stressed_var_es(w, cov_now, c, mc_t)
        tag = int(round(c * 100))
        rows.append({"Scenario": f"Stressed VaR {tag}% (vol x2, corr 0.85) - parametric",
                     "Type": "Stressed parameters", "Portfolio return": -pv,
                     "P&L (INR)": -pv * args.value})
        rows.append({"Scenario": f"Stressed ES {tag}% (vol x2, corr 0.85) - MC Student-t",
                     "Type": "Stressed parameters", "Portfolio return": -me,
                     "P&L (INR)": -me * args.value})
    stress = pd.DataFrame(rows)
    print("\n=== Stress tests ===")
    print(stress.to_string(index=False))
    stress.to_csv(os.path.join(args.out, "stress_tests.csv"), index=False)

    # ---- plots
    plot_distribution(pd.Series(port[-args.window * 4:]).values, point, args.out)
    for c in CONF_LEVELS:
        plot_backtest(bt, c, args.out)
    plot_stress(stress, args.out)
    print(f"\nDone. Tables and charts saved in: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
