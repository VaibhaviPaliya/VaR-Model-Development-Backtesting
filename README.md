# VaR Model Development & Backtesting

Market-risk project in Python: 1-day **Value-at-Risk** and **Expected Shortfall** for a Nifty 50
large-cap equity portfolio, with model validation and stress testing.

## Methods
- **VaR / ES (95%, 99%):** Historical simulation, Parametric (variance-covariance), Monte Carlo (Cholesky; normal or Student-t)
- **Backtesting (rolling 500-day window):** Kupiec POF, Christoffersen independence & conditional coverage, Basel traffic-light, ES ratio
- **Stress testing:** historical replays (2008 GFC, 2013 taper tantrum, 2020 COVID), hypothetical sector shocks, stressed vol/correlation VaR

## Data
[NIFTY-50 Stock Market Data (2000-2021)](https://www.kaggle.com/rohanrao/nifty50-stock-market-data) by Rohan Rao (Kaggle).
The data is not stored in this repo; download it yourself:

```bash
pip install kaggle
kaggle datasets download -d rohanrao/nifty50-stock-market-data --unzip -p nifty50-stock-market-data
```

## Run
```bash
pip install -r requirements.txt
python var_model_development_backtesting.py --data-dir ./nifty50-stock-market-data
# pipeline test without data:
python var_model_development_backtesting.py --synthetic
```
Useful flags: `--window`, `--start-date`, `--value`, `--mc-dist {normal,t}`, `--out`.
Outputs (CSV tables + PNG charts) go to `./var_outputs`.

## Results
_Add your key findings and 2-3 charts here after running on real data
(e.g. exception counts per model, Kupiec p-values, worst stress scenario)._

## Limitations
- Fixed weights, 1-day horizon, no transaction costs or liquidity adjustment
- Stock prices may contain unadjusted corporate actions (a jump filter is included)
- Sector shocks are illustrative assumptions, not calibrated forecasts

## Disclaimer
For educational purposes only; not investment advice.
