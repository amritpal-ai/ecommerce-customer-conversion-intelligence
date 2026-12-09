"""
Backend evidence script (not part of the dashboard).

    python experiments.py                         summary across ALL datasets
    python experiments.py ecommerce_original.csv  full detail for one dataset

Prints the numbers behind the key modelling decisions: target choice, model comparison
against the naive baseline, and which model is selected.
"""

import sys
from pathlib import Path

import pandas as pd

from engine import config as C
from engine import data as D
from engine import datasets as DS
from engine import models as M

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 90)

BASE = Path(__file__).resolve().parent


def analyse(item):
    P = D.prepare(pd.read_csv(item["path"]))
    table = M.evaluate_models(P.X, P.y, P.spec.numeric, P.spec.categorical)
    sel = M.select_model(table)
    details = M.inspect_model(P.X, P.y, P.groups, sel["selected"], P.spec.numeric, P.spec.categorical)
    return P, table, sel, details


def summary():
    rows = []
    for item in DS.list_datasets(BASE):
        P, table, sel, details = analyse(item)
        top = details["importance"].iloc[-1]
        top_product = P.product_table.loc[P.product_table["Revenue"].idxmax()]
        rows.append(
            {
                "Dataset": item["name"],
                "Customers": len(P.data),
                "Inputs": len(P.spec.all),
                "High-value threshold": D.fmt_money(P.spend_threshold),
                "Top product": top_product["Product"],
                "90d retention": D.fmt_pct(P.overall_retention[90], 0),
                "Selected model": sel["selected"],
                "Accuracy": D.fmt_pct(sel["selected_row"]["CV accuracy"]),
                "Baseline": D.fmt_pct(sel["baseline_accuracy"], 0),
                "Strongest signal": C.FEATURE_DISPLAY[top["Feature"]],
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))


def detail(file_name):
    item = next((d for d in DS.list_datasets(BASE) if d["file"] == file_name), None)
    if item is None:
        sys.exit(f"Dataset '{file_name}' not found in /{C.DATASETS_DIR}")

    P, table, sel, details = analyse(item)
    data, y = P.data, P.y
    print(f"{item['name']}: {len(data)} customers, {len(P.tx)} transactions, "
          f"threshold {D.fmt_money(P.spend_threshold)}")
    print(f"Inputs: {', '.join(P.spec.all)}\n")

    print("=== Target selection evidence ===")
    candidates = pd.DataFrame(
        {
            "Repeat purchase (2+ orders)": (data["Purchase_Count"] > 1).astype(int),
            "Repurchase within 30 days": (data["Days_To_Repurchase"] <= 30).astype(int),
            "High-value customer (spend > median)": y,
        }
    )
    exp = M.target_experiment(P.X, candidates, P.spec.numeric, P.spec.categorical)
    for col in ["Positive rate", "Naive baseline accuracy", "Random Forest CV accuracy"]:
        exp[col] = exp[col].map(D.fmt_pct)
    exp["Lift over baseline"] = exp["Lift over baseline"].map(lambda v: f"{v * 100:+.1f} pts")
    print(exp.to_string(index=False), "\n")

    print("=== Model comparison (cross-validated) ===")
    show = table.sort_values("CV accuracy", ascending=False).copy()
    for col in show.columns[1:]:
        show[col] = show[col].map(lambda v, c=col: f"{v:.2f}" if c == "CV ROC-AUC" else f"{v * 100:.1f}%")
    print(show.to_string(index=False), "\n")

    print("=== Selection (one-standard-error rule) ===")
    print(f"Highest mean accuracy : {sel['best_mean_model']} ({sel['best_mean_accuracy'] * 100:.1f}%)")
    print(f"Statistically tied    : {', '.join(sel['tied'])}")
    print(f"Selected (simplest)   : {sel['selected']}")
    print("\n=== Input importance ===")
    print(details["importance"].sort_values("Accuracy drop", ascending=False).to_string(index=False))


if __name__ == "__main__":
    detail(sys.argv[1]) if len(sys.argv) > 1 else summary()
