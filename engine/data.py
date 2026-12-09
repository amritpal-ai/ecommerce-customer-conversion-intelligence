"""
Data preparation, parsing, product retention and statistics.
Pure pandas / numpy / scipy: no UI code, so it can be tested and reused anywhere.
"""

from dataclasses import dataclass
import ast
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

from . import config as C


# ---------------------------------------------------------------- helpers
def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def fmt_pct(value, digits: int = 1) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def fmt_money(value) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{C.CURRENCY}{value:,.2f}"


def wilson_interval(successes: int, n: int, z: float = 1.96):
    """95% Wilson confidence interval for a proportion (good for small n)."""
    if n == 0:
        return np.nan, np.nan
    p = successes / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


# ---------------------------------------------------------------- parsing
def parse_structured_records(value):
    """Parse the JSON / Python-dict / list variants found in the CSV."""
    if pd.isna(value):
        return []

    text = str(value).strip()
    if not text:
        return []

    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]
            if isinstance(parsed, dict):
                return [parsed]
        except (ValueError, SyntaxError, TypeError):
            continue

    # Fallback: several dicts pasted next to each other without brackets
    records = []
    for match in re.findall(r"\{.*?\}", text):
        try:
            parsed = ast.literal_eval(match)
            if isinstance(parsed, dict):
                records.append(parsed)
        except (ValueError, SyntaxError, TypeError):
            continue
    return records


def _first_present(record: dict, keys):
    for key in keys:
        if record.get(key) not in (None, ""):
            return record[key]
    return None


def purchase_features(series: pd.Series) -> pd.DataFrame:
    output = []
    for value in series:
        records = parse_structured_records(value)
        prices = []
        for record in records:
            try:
                prices.append(float(record.get("Price")))
            except (TypeError, ValueError):
                pass
        output.append(
            {
                "Purchase_Count": len(records),
                "Purchase_Total": float(np.sum(prices)) if prices else np.nan,
            }
        )
    return pd.DataFrame(output, index=series.index)


def browsing_features(series: pd.Series) -> pd.DataFrame:
    """Browsing behaviour: volume, number of distinct active days, main category of interest."""
    rows = []
    for value in series:
        records = parse_structured_records(value)

        days = set()
        categories = []
        for rec in records:
            stamp = _first_present(rec, ["Timestamp", "timestamp", "Date"])
            parsed = pd.to_datetime(stamp, errors="coerce") if stamp else pd.NaT
            if not pd.isna(parsed):
                days.add(parsed.date())
            category = _first_present(rec, ["Product Category", "Category", "category"])
            if category:
                categories.append(str(category))

        rows.append(
            {
                "Browsing_Event_Count": len(records),
                "Browsing_Active_Days": float(len(days)) if days else np.nan,
                "Browsing_Interest": (
                    pd.Series(categories).mode().iloc[0] if categories else "Not recorded"
                ),
            }
        )
    return pd.DataFrame(rows, index=series.index)


def extract_review_rating(value):
    """Average star rating found in the review text (NaN if none stated)."""
    if pd.isna(value):
        return np.nan

    text = str(value)
    ratings = re.findall(
        r"""["']?Rating["']?\s*:\s*([0-9]+(?:\.[0-9]+)?)""",
        text,
        flags=re.IGNORECASE,
    )
    if not ratings:
        ratings = re.findall(
            r"([0-9]+(?:\.[0-9]+)?)\s*stars?", text, flags=re.IGNORECASE
        )
    if not ratings:
        return np.nan

    numeric = pd.to_numeric(pd.Series(ratings), errors="coerce").dropna()
    return float(numeric.mean()) if not numeric.empty else np.nan


def engineer_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    data = pd.concat(
        [
            raw.copy(),
            purchase_features(raw["Purchase History"]),
            browsing_features(raw["Browsing History"]),
        ],
        axis=1,
    )
    if "Product Reviews" in data.columns:
        data["Review_Rating"] = data["Product Reviews"].apply(extract_review_rating)
    else:
        data["Review_Rating"] = np.nan
    return data


# ---------------------------------------------------------------- products & retention
def extract_transactions(frame: pd.DataFrame) -> pd.DataFrame:
    """Flatten every purchase inside 'Purchase History' into one row each."""
    rows = []
    for record_id, value in frame["Purchase History"].items():
        for rec in parse_structured_records(value):
            product = _first_present(rec, ["Category", "Product Category", "category"])
            date = _first_present(rec, ["Date", "Purchase Date", "date"])
            try:
                price = float(rec.get("Price"))
            except (TypeError, ValueError):
                price = np.nan
            rows.append(
                {
                    "Record": record_id,
                    "Date": pd.to_datetime(date, errors="coerce"),
                    "Product": str(product) if product else "Unknown",
                    "Price": price,
                }
            )
    return pd.DataFrame(rows, columns=["Record", "Date", "Product", "Price"])


def build_entry_cohort(tx: pd.DataFrame) -> pd.DataFrame:
    """
    One row per customer record: the product bought FIRST (by date) and the
    number of days until the next purchase (NaN = never came back).
    """
    dated = tx.dropna(subset=["Date"]).sort_values(["Record", "Date"], kind="stable")
    dated = dated.assign(Order=dated.groupby("Record").cumcount())

    first = dated[dated["Order"] == 0].set_index("Record")
    second = dated[dated["Order"] == 1].set_index("Record")

    cohort = pd.DataFrame(
        {
            "Entry_Product": first["Product"],
            "Entry_Date": first["Date"],
            "Entry_Value": first["Price"],
        }
    )
    cohort["Days_To_Repurchase"] = (second["Date"] - first["Date"]).dt.days
    return cohort


def retention_rate(days: pd.Series, window: int):
    """Share of a cohort that purchased again within `window` days."""
    if len(days) == 0:
        return np.nan
    return float((days <= window).sum() / len(days))


def build_product_table(tx, cohort, data) -> pd.DataFrame:
    total_revenue = tx["Price"].sum()
    rows = []

    for product in sorted(tx["Product"].unique()):
        p_tx = tx[tx["Product"] == product]
        coh = cohort[cohort["Entry_Product"] == product]
        buyer_ids = p_tx["Record"].unique()

        row = {
            "Product": product,
            "Buyers": int(len(buyer_ids)),
            "Orders": int(len(p_tx)),
            "Revenue": float(p_tx["Price"].sum()),
            "Revenue share": float(p_tx["Price"].sum() / total_revenue),
            "Avg order value": float(p_tx["Price"].mean()),
            "Cohort n": int(len(coh)),
            "Median days to repurchase": float(coh["Days_To_Repurchase"].median()),
            "Avg rating": float(data.loc[buyer_ids, "Review_Rating"].mean()),
        }
        for window in C.RETENTION_WINDOWS:
            row[f"Retention {window}d"] = retention_rate(coh["Days_To_Repurchase"], window)
        rows.append(row)

    return pd.DataFrame(rows)


def repurchase_curve(cohort: pd.DataFrame, step: int = 5) -> pd.DataFrame:
    """Cumulative % of each first-purchase cohort that has repurchased by day d."""
    longest = cohort["Days_To_Repurchase"].max()
    horizon = 120 if pd.isna(longest) else int(np.ceil((longest + 1) / 15) * 15)

    groups = [("All products", cohort)] + [
        (name, grp) for name, grp in cohort.groupby("Entry_Product")
    ]

    rows = []
    for name, grp in groups:
        for day in range(0, horizon + 1, step):
            rows.append(
                {
                    "Product": name,
                    "Days since first purchase": day,
                    "Customers who repurchased (%)": 100
                    * retention_rate(grp["Days_To_Repurchase"], day),
                }
            )
    return pd.DataFrame(rows)


def retention_story(product_table, cohort, product: str, window: int) -> dict:
    """Numbers behind the 'selected product retention' message."""
    days = cohort.loc[cohort["Entry_Product"] == product, "Days_To_Repurchase"]
    n = len(days)
    k = int((days <= window).sum())
    lo, hi = wilson_interval(k, n)

    col = f"Retention {window}d"
    ranked = product_table.dropna(subset=[col]).sort_values(col, ascending=False)
    top, low = ranked.iloc[0], ranked.iloc[-1]
    t_lo, t_hi = wilson_interval(round(top[col] * top["Cohort n"]), int(top["Cohort n"]))
    l_lo, l_hi = wilson_interval(round(low[col] * low["Cohort n"]), int(low["Cohort n"]))

    return {
        "n": n,
        "k": k,
        "rate": k / n if n else np.nan,
        "ci_low": lo,
        "ci_high": hi,
        "overall": retention_rate(cohort["Days_To_Repurchase"], window),
        "top_product": top["Product"],
        "top_rate": float(top[col]),
        "low_product": low["Product"],
        "low_rate": float(low[col]),
        "overlap": bool((t_lo <= l_hi) and (l_lo <= t_hi)),
    }


# ---------------------------------------------------------------- statistics
def chi_square_test(categories: pd.Series, y: pd.Series):
    """Chi-Square test of independence between a category and the target."""
    table = pd.crosstab(categories, y)
    for value in (0, 1):
        if value not in table.columns:
            table[value] = 0
    table = table[[0, 1]]
    table.index.name = "Group"

    if table.shape[0] < 2:
        return None

    chi2, p_value, dof, expected = chi2_contingency(table.values)
    n_total = table.values.sum()
    return {
        "table": table,
        "chi2": float(chi2),
        "p": float(p_value),
        "dof": int(dof),
        "v": float(np.sqrt(chi2 / (n_total * (min(table.shape) - 1)))),
        "low_cells": int((expected < 5).sum()),
        "cells": int(expected.size),
    }


def _holm_adjust(p_values: list) -> list:
    """Holm-Bonferroni correction for running several tests at once."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def screen_inputs(data: pd.DataFrame, y: pd.Series, spec) -> pd.DataFrame:
    """
    Statistical screening of every model input against customer value.
      numeric inputs      -> Mann-Whitney U test (robust to skew), effect = rank-biserial correlation
      categorical inputs  -> Chi-Square test of independence, effect = Cramer's V
    p-values are Holm-adjusted because several inputs are tested at once.
    """
    rows = []

    for col in spec.numeric:
        values = pd.to_numeric(data[col], errors="coerce")
        high, low = values[y == 1].dropna(), values[y == 0].dropna()
        if len(high) < 3 or len(low) < 3 or values.nunique() < 2:
            continue
        u_stat, p_value = mannwhitneyu(high, low, alternative="two-sided")
        effect = 2 * u_stat / (len(high) * len(low)) - 1  # >0: higher among high-value customers
        rows.append(
            {
                "Input": col, "Type": "Numeric", "Test": "Mann-Whitney U",
                "p": float(p_value), "Effect size": float(abs(effect)),
                "Pattern": (
                    f"Higher for high-value (median {high.median():.1f} vs {low.median():.1f})"
                    if effect > 0 else
                    f"Lower for high-value (median {high.median():.1f} vs {low.median():.1f})"
                ),
            }
        )

    for col in spec.categorical:
        result = chi_square_test(data[col].astype(str), y)
        if result is None:
            continue
        share = (result["table"][1] / result["table"].sum(axis=1)).sort_values(ascending=False)
        rows.append(
            {
                "Input": col, "Type": "Categorical", "Test": "Chi-Square",
                "p": result["p"], "Effect size": result["v"],
                "Pattern": f"Highest high-value share: {share.index[0]} ({share.iloc[0] * 100:.0f}%)",
            }
        )

    screened = pd.DataFrame(rows)
    if screened.empty:
        return screened
    screened["p adjusted"] = _holm_adjust(screened["p"].tolist())
    screened["Significant"] = screened["p adjusted"] < 0.05
    return screened.sort_values("Effect size", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- feature selection
@dataclass(frozen=True)
class FeatureSpec:
    """Which inputs the model uses for a given dataset."""
    numeric: tuple
    categorical: tuple

    @property
    def all(self) -> list:
        return list(self.numeric) + list(self.categorical)

    @property
    def extended(self) -> bool:
        return any(c in self.all for c in C.EXTENDED_NUMERIC + C.EXTENDED_CATEGORICAL)


def build_feature_spec(data: pd.DataFrame) -> FeatureSpec:
    """Core inputs always; extended inputs only when the dataset can support them."""
    numeric = list(C.CORE_NUMERIC)
    categorical = list(C.CORE_CATEGORICAL)

    if len(data) >= C.EXTENDED_MIN_ROWS:
        for col in C.EXTENDED_NUMERIC:
            if col in data.columns and pd.to_numeric(data[col], errors="coerce").nunique() > 1:
                numeric.append(col)
        for col in C.EXTENDED_CATEGORICAL:
            if col not in data.columns:
                continue
            levels = data[col].astype(str).value_counts()
            levels = levels[~levels.index.isin(["Not recorded", "Unknown"])]
            if (levels >= C.RARE_CATEGORY_MIN_COUNT).sum() >= 2:
                categorical.append(col)

    return FeatureSpec(tuple(numeric), tuple(categorical))


# ---------------------------------------------------------------- orchestration
@dataclass
class Prepared:
    data: pd.DataFrame
    tx: pd.DataFrame
    cohort: pd.DataFrame
    product_table: pd.DataFrame
    spend_threshold: float
    total_revenue: float
    overall_retention: dict
    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series
    spec: FeatureSpec
    removed_on_load: list
    skipped: int = 0


def prepare(raw_df: pd.DataFrame) -> Prepared:
    """Raw CSV -> everything the app and the models need."""
    removed_names = {normalize_name(c) for c in C.REMOVED_COLUMNS}
    removed_on_load = [c for c in raw_df.columns if normalize_name(c) in removed_names]
    raw = raw_df.drop(columns=removed_on_load)

    missing = [c for c in C.REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"The CSV is missing required column(s): {', '.join(missing)}")

    # Rows with a purchase history that exists but cannot be read are skipped,
    # rather than being silently scored as "zero spend".
    history = raw["Purchase History"]
    has_text = history.notna() & (history.astype(str).str.strip() != "")
    readable = history.apply(lambda v: len(parse_structured_records(v)) > 0)
    unreadable = has_text & ~readable
    skipped = int(unreadable.sum())
    raw = raw[~unreadable].reset_index(drop=True)

    if len(raw) < 30:
        raise ValueError("The dataset needs at least 30 readable customers to be analysed.")

    data = engineer_dataset(raw)
    for col in ["Gender", "Location"]:
        if col in data.columns:
            data[col] = data[col].fillna("Unknown").astype(str)
    data["Purchase_Total"] = data["Purchase_Total"].fillna(0.0)

    spend_threshold = float(data["Purchase_Total"].median())
    data[C.TARGET_COL] = (data["Purchase_Total"] > spend_threshold).astype(int)
    if data[C.TARGET_COL].nunique() != 2:
        raise ValueError("The high-value target has a single class; cannot continue.")

    tx = extract_transactions(raw)
    if tx.empty:
        raise ValueError("No purchase transactions could be parsed from 'Purchase History'.")

    cohort = build_entry_cohort(tx)
    data = data.join(cohort)
    data["Entry_Product"] = data["Entry_Product"].fillna("Unknown")
    data["Customer value"] = data[C.TARGET_COL].map(C.TARGET_LABELS)

    spec = build_feature_spec(data)
    X = data[spec.all].copy()
    for column in spec.numeric:
        X[column] = pd.to_numeric(X[column], errors="coerce")

    return Prepared(
        data=data,
        tx=tx,
        cohort=cohort,
        product_table=build_product_table(tx, cohort, data),
        spend_threshold=spend_threshold,
        total_revenue=float(tx["Price"].sum()),
        overall_retention={
            w: retention_rate(cohort["Days_To_Repurchase"], w)
            for w in C.RETENTION_WINDOWS
        },
        X=X,
        y=data[C.TARGET_COL].astype(int),
        groups=data["Customer ID"],
        spec=spec,
        removed_on_load=removed_on_load,
        skipped=skipped,
    )
