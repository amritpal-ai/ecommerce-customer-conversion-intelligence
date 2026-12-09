"""Dataset catalogue: discovers the CSV files in /datasets. No UI code."""

import json
from pathlib import Path

import pandas as pd

from . import config as C


def list_datasets(base_dir) -> list:
    """Every CSV in the datasets folder, with name / description from catalog.json."""
    folder = Path(base_dir) / C.DATASETS_DIR
    if not folder.exists():
        return []

    meta, order = {}, {}
    catalog_file = folder / "catalog.json"
    if catalog_file.exists():
        try:
            for position, entry in enumerate(json.loads(catalog_file.read_text())):
                meta[entry["file"]] = entry
                order[entry["file"]] = position
        except (ValueError, KeyError, TypeError):
            pass

    items = []
    for path in sorted(folder.glob("*.csv")):
        info = meta.get(path.name, {})
        try:
            rows = len(pd.read_csv(path, usecols=[0]))
        except Exception:  # noqa: BLE001
            continue
        items.append(
            {
                "file": path.name,
                "path": str(path),
                "mtime": path.stat().st_mtime,
                "name": info.get("name", path.stem.replace("_", " ").title()),
                "description": info.get("description", "Custom dataset."),
                "synthetic": bool(info.get("synthetic", False)),
                "rows": rows,
            }
        )
    items.sort(key=lambda d: order.get(d["file"], 999))
    return items
