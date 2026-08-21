"""
Generates a synthetic daily product demand dataset with trend, weekly
seasonality, and yearly seasonality for the Predictive Demand Forecasting
project.

Run: python generate_data.py
Produces: data/demand.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(3)

PRODUCTS = ["SKU-101", "SKU-102", "SKU-103"]
DATE_RANGE = pd.date_range("2022-01-01", "2024-12-31", freq="D")


def generate_series(base, growth_per_day, weekly_amp, yearly_amp, noise_std, t):
    weekday_effect = weekly_amp * np.sin(2 * np.pi * (t % 7) / 7)
    yearly_effect = yearly_amp * np.sin(2 * np.pi * (t % 365) / 365 + 4.7)
    trend = base + growth_per_day * t
    noise = np.random.normal(0, noise_std)
    return max(0, trend + weekday_effect + yearly_effect + noise)


def generate():
    rows = []
    params = {
        "SKU-101": dict(base=120, growth=0.03, weekly_amp=15, yearly_amp=30, noise=10),
        "SKU-102": dict(base=60, growth=0.015, weekly_amp=8, yearly_amp=20, noise=7),
        "SKU-103": dict(base=200, growth=-0.01, weekly_amp=25, yearly_amp=40, noise=15),  # declining product
    }
    for product in PRODUCTS:
        p = params[product]
        for t, date in enumerate(DATE_RANGE):
            demand = generate_series(p["base"], p["growth"], p["weekly_amp"], p["yearly_amp"], p["noise"], t)
            rows.append({
                "date": date,
                "product": product,
                "units_demanded": int(round(demand)),
            })

    df = pd.DataFrame(rows)
    out_dir = Path(__file__).parent / "data"
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "demand.csv", index=False)
    print(f"Generated {len(df):,} rows across {len(PRODUCTS)} SKUs -> data/demand.csv")


if __name__ == "__main__":
    generate()
