# Predictive Demand Forecasting

Builds and validates time-series forecasting models for daily product
demand, benchmarks them against a naive baseline, and estimates the
resulting reduction in stockout risk.

## Business Problem
A company managing inventory across multiple SKUs wants to know:
- Can we forecast daily demand more accurately than a simple rolling average?
- How much does a better forecast reduce the risk of running out of stock?
- Which products benefit most from improved forecasting?

## Approach
1. **Data preparation** — daily demand per SKU with trend, weekly
   seasonality, and yearly seasonality (`generate_data.py` simulates this,
   including one deliberately declining product to make the comparison
   meaningful).
2. **Baseline forecast** — a naive model using the prior 7-day rolling
   average, carried forward.
3. **Trend model forecast** — Holt-Winters exponential smoothing
   (additive trend + weekly seasonality), evaluated on a held-out test
   window per product.
4. **Accuracy comparison** — Mean Absolute Error (MAE) compared between
   the two approaches for each product.
5. **Stockout-risk estimation** — a simplified safety-stock proxy compares
   how often each forecast would have under-predicted actual demand.
6. **Recommendations** — translated into concrete inventory planning actions.

## Tools Used
Python (pandas, statsmodels, matplotlib, seaborn) — this workflow maps to
a PySpark-scale pipeline in production and an inventory-planning
dashboard (Power BI/Tableau) for business stakeholders.

## How to Run
```bash
pip install -r requirements.txt
python generate_data.py   # creates data/demand.csv
python analysis.py        # creates output/ with charts + findings.md
```

## Outputs
- `output/forecast_<SKU>.png` — one chart per product
- `output/forecast_error_summary.png`
- `output/findings.md` — accuracy table, stockout-risk estimate, and recommendations

## Key Finding (example)
The trend + seasonality model reduces forecast error versus the naive
rolling-average baseline for every product, with the largest gains on the
most seasonal and declining SKUs — showing where improved forecasting
would have the most inventory-cost impact.

## Note on Data
This project uses **synthetically generated data** (see `generate_data.py`)
with engineered trend and seasonal patterns, for demonstration purposes.
The stockout-risk figure is a simplified illustrative proxy, not a full
inventory optimization model. The analysis approach generalizes directly
to real demand/inventory data in the same shape (date, product, units_demanded).
