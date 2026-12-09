"""
Generates the SYNTHETIC sample datasets in /datasets (seeded, so fully reproducible).

    python tools/generate_datasets.py

These are simulated customers, NOT real data. They follow the same schema (and the same
messy formats) as the original E-commerce.csv so the whole pipeline can be exercised on
datasets of different size, products and behaviour. Each one has a different "story":

  * Fashion & Lifestyle : time on site is the strongest value signal
  * Electronics         : age and browsing interest matter most
  * Grocery & Home      : browsing intensity and location matter most
  * Boutique Pilot      : tiny dataset (shows how the app behaves with little data)
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent.parent / "datasets"

CONFIGS = [
    {
        "file": "fashion_lifestyle_400.csv",
        "name": "Fashion & Lifestyle Store",
        "description": "Online fashion retailer. Customers who spend longer on the site "
                       "tend to spend more.",
        "n": 400, "seed": 11, "id_start": 2000,
        "cats": {  # log-price mean, log-price sd, mean days to next order, base popularity
            "Clothing": (3.9, 0.45, 35, 1.0),
            "Footwear": (4.2, 0.40, 55, 0.7),
            "Accessories": (3.2, 0.50, 45, 0.6),
            "Beauty": (3.4, 0.35, 28, 0.8),
        },
        "cities": ["City A", "City B", "City C", "City D", "City E", "City F"],
        "city_effect": [0.10, 0.05, 0.0, 0.0, -0.05, -0.10],
        "interest_effect": {"Clothing": 0.0, "Footwear": 0.1, "Accessories": -0.05, "Beauty": 0.0},
        "age_mu": 31, "age_sd": 9, "age_effect": 0.05,
        "c_time": 0.92, "c_events": 0.30, "time_mu": 4.7, "time_sd": 0.55,
        "base_orders": 1.0, "ev_lambda": 2.2,
    },
    {
        "file": "electronics_marketplace_600.csv",
        "name": "Electronics Marketplace",
        "description": "Consumer electronics and gaming. Older customers and those browsing "
                       "premium categories spend more.",
        "n": 600, "seed": 23, "id_start": 5000,
        "cats": {
            "Electronics": (5.5, 0.55, 70, 1.0),
            "Gaming": (5.0, 0.50, 40, 0.7),
            "Home & Garden": (4.4, 0.45, 60, 0.7),
            "Office Supplies": (3.6, 0.40, 30, 0.6),
        },
        "cities": ["City A", "City B", "City C", "City D", "City E", "City F", "City G", "City H"],
        "city_effect": [0.0, 0.0, 0.05, 0.0, -0.05, 0.0, 0.0, 0.0],
        "interest_effect": {"Electronics": 0.55, "Gaming": 0.30, "Home & Garden": 0.0, "Office Supplies": -0.45},
        "age_mu": 38, "age_sd": 12, "age_effect": 0.34,
        "c_time": 0.40, "c_events": 0.25, "time_mu": 4.9, "time_sd": 0.5,
        "base_orders": 0.9, "ev_lambda": 2.6,
    },
    {
        "file": "grocery_home_800.csv",
        "name": "Grocery & Home Essentials",
        "description": "High-frequency, low-ticket shopping. Browsing intensity and "
                       "location drive customer value.",
        "n": 800, "seed": 37, "id_start": 9000,
        "cats": {
            "Grocery": (3.3, 0.40, 14, 1.2),
            "Home Essentials": (3.5, 0.45, 25, 0.8),
            "Personal Care": (3.2, 0.40, 21, 0.7),
            "Pet Supplies": (3.7, 0.40, 30, 0.5),
        },
        "cities": ["City A", "City B", "City C", "City D", "City E", "City F", "City G", "City H"],
        "city_effect": [0.35, 0.25, 0.10, 0.0, -0.05, -0.15, -0.25, -0.35],
        "interest_effect": {"Grocery": 0.1, "Home Essentials": 0.0, "Personal Care": 0.0, "Pet Supplies": 0.15},
        "age_mu": 40, "age_sd": 13, "age_effect": 0.04,
        "c_time": 0.20, "c_events": 0.85, "time_mu": 4.4, "time_sd": 0.5,
        "base_orders": 2.2, "ev_lambda": 3.0,
    },
    {
        "file": "boutique_pilot_120.csv",
        "name": "Local Boutique Pilot",
        "description": "Very small pilot dataset. Useful for seeing how conclusions behave "
                       "when data is scarce.",
        "n": 120, "seed": 41, "id_start": 7000,
        "cats": {
            "Jewellery": (4.6, 0.50, 60, 0.8),
            "Clothing": (4.0, 0.45, 45, 1.0),
            "Home Decor": (4.1, 0.45, 70, 0.7),
        },
        "cities": ["City A", "City B", "City C", "City D"],
        "city_effect": [0.0, 0.0, 0.0, 0.0],
        "interest_effect": {"Jewellery": 0.15, "Clothing": 0.0, "Home Decor": 0.0},
        "age_mu": 36, "age_sd": 10, "age_effect": 0.10,
        "c_time": 0.80, "c_events": 0.35, "time_mu": 4.6, "time_sd": 0.5,
        "base_orders": 0.9, "ev_lambda": 2.0,
    },
]


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _purchase_text(rng, records):
    """Mimic the three layouts found in the original file."""
    style = rng.choice(["json", "json_alt", "pydict"], p=[0.6, 0.25, 0.15])
    if rng.random() < 0.5:
        records = records[::-1]
    if style == "json":
        return json.dumps(
            [{"Date": r["date"], "Category": r["cat"], "Price": r["price"]} for r in records]
        )
    if style == "json_alt":
        return json.dumps(
            [{"Product Category": r["cat"], "Purchase Date": r["date"], "Price": r["price"]}
             for r in records]
        )
    return ",".join(
        str({"Purchase Date": r["date"], "Product Category": r["cat"], "Price": r["price"]})
        for r in records
    )


def _review_text(rng, h, cat):
    roll = rng.random()
    rating = int(np.clip(round(3.6 + 0.4 * h + rng.normal(0, 0.8)), 1, 5))
    if roll < 0.50:
        return f"Good {cat.lower()} purchase, would recommend. Rating: {rating} stars."
    if roll < 0.72:
        return json.dumps({"Product 1": {"Rating": rating, "Review": "Solid quality for the price."}})
    if roll < 0.92:
        return "Great customer service!"
    return ""


def make_dataset(cfg) -> pd.DataFrame:
    rng = np.random.default_rng(cfg["seed"])
    cats = list(cfg["cats"].keys())
    pop = np.array([cfg["cats"][c][3] for c in cats], dtype=float)
    rows = []

    for i in range(cfg["n"]):
        h = rng.normal()  # hidden "customer propensity"; never stored in the file
        age = int(np.clip(rng.normal(cfg["age_mu"], cfg["age_sd"]), 18, 72))
        age_z = (age - cfg["age_mu"]) / cfg["age_sd"]
        gender = str(rng.choice(["Female", "Male", "Other"], p=[0.5, 0.42, 0.08]))
        city_idx = rng.integers(len(cfg["cities"]))
        city = str(cfg["cities"][city_idx])

        interest = str(rng.choice(cats, p=pop / pop.sum()))

        # ---- observable behaviour (correlated with the hidden propensity)
        c_t, c_e = cfg["c_time"], cfg["c_events"]
        time_on_site = float(np.clip(
            np.exp(cfg["time_mu"] + cfg["time_sd"] * (c_t * h + np.sqrt(1 - c_t ** 2) * rng.normal())),
            15, 900,
        ))
        n_events = int(np.clip(1 + rng.poisson(cfg["ev_lambda"] * np.exp(0.7 * c_e * h)), 1, 16))
        active_days = int(np.clip(round(n_events / (1 + rng.poisson(0.6))), 1, n_events))

        # ---- purchases (what the customer actually bought)
        lam = np.exp(
            np.log(cfg["base_orders"]) + 0.55 * h + cfg["age_effect"] * age_z
            + cfg["city_effect"][city_idx] + cfg["interest_effect"][interest]
        )
        n_orders = int(np.clip(1 + round(lam + rng.normal(0, 0.30)), 1, 8))

        weights = pop.copy()
        weights[cats.index(interest)] *= 2.5
        weights /= weights.sum()

        start = datetime(2022, 1, 1) + timedelta(days=int(rng.integers(0, 330)))
        when = start
        purchases = []
        for k in range(n_orders):
            cat = str(rng.choice(cats, p=weights))
            mu, sd, gap, _ = cfg["cats"][cat]
            price = float(np.exp(rng.normal(mu + 0.22 * h + 0.8 * cfg["age_effect"] * age_z, sd * 0.5)))
            purchases.append({"date": when.strftime("%Y-%m-%d"), "cat": cat, "price": round(price, 2)})
            when = when + timedelta(days=int(np.clip(rng.exponential(gap) + 3, 3, 150)))

        # ---- browsing history
        day_offsets = sorted(rng.choice(np.arange(0, 21), size=active_days, replace=False))
        iso = rng.random() < 0.5
        browsing = []
        for e in range(n_events):
            day = start - timedelta(days=int(day_offsets[e % active_days]))
            stamp = day + timedelta(hours=int(rng.integers(7, 23)), minutes=int(rng.integers(0, 60)))
            ts = stamp.strftime("%Y-%m-%dT%H:%M:%SZ") if iso else stamp.strftime("%Y-%m-%d %H:%M:%S")
            event = {"Timestamp": ts}
            if rng.random() < 0.88:
                event["Product Category"] = interest if rng.random() < 0.6 else str(rng.choice(cats))
            browsing.append(event)

        rows.append(
            {
                "Customer ID": cfg["id_start"] + i,
                "Age": age,
                "Gender": gender,
                "Location": city,
                "Purchase History": _purchase_text(rng, purchases),
                "Browsing History": json.dumps(browsing),
                "Product Reviews": _review_text(rng, h, purchases[0]["cat"]),
                "Time on Site": round(time_on_site, 2),
            }
        )
    return pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    catalog = []
    for cfg in CONFIGS:
        df = make_dataset(cfg)
        df.to_csv(OUT_DIR / cfg["file"], index=False, lineterminator="\r\n")
        print(f"{cfg['file']:34s} {len(df):4d} rows")
        catalog.append(
            {"file": cfg["file"], "name": cfg["name"], "description": cfg["description"], "synthetic": True}
        )

    # Keep the original dataset first in the catalog.
    catalog.insert(
        0,
        {
            "file": "ecommerce_original.csv",
            "name": "E-Commerce Original",
            "description": "The original project dataset: 50 customer records with mixed-format "
                           "purchase and browsing histories.",
            "synthetic": False,
        },
    )
    (OUT_DIR / "catalog.json").write_text(json.dumps(catalog, indent=2))
    print("catalog.json written")


if __name__ == "__main__":
    main()
