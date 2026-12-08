"""Index of Item-Objective Congruence (IOC; Rovinelli & Hambleton, 1977).

Each expert rates every indicator +1 (congruent), 0 (unsure) or -1 (not
congruent). IOC = mean rating per indicator.
    IOC >= 0.67  good content validity
    IOC >= 0.50  acceptable (pass)
    IOC <  0.50  revise or remove
Ratings CSV columns: indicator_id,expert_id,rating
"""

from __future__ import annotations

import copy

import pandas as pd

from .kb import EXPECTED_IDS

PASS_THRESHOLD = 0.5
GOOD_THRESHOLD = 0.67
RATING_COLUMNS = ["indicator_id", "expert_id", "rating"]


def load_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a ratings table; ratings may be written as +1 / 1 / 0 / -1."""
    missing = [c for c in RATING_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"IOC ratings: missing columns {missing} (expected {RATING_COLUMNS})")
    df = df[RATING_COLUMNS].copy()
    df["indicator_id"] = df["indicator_id"].astype(str).str.strip()
    df["expert_id"] = df["expert_id"].astype(str).str.strip()
    df["rating"] = pd.to_numeric(df["rating"].astype(str).str.strip().str.lstrip("+"),
                                 errors="coerce")
    bad = df[~df["rating"].isin([-1, 0, 1])]
    if len(bad):
        raise ValueError(f"IOC ratings: rating must be +1, 0 or -1 (bad rows: {list(bad.index[:5])})")
    return df


def compute_ioc(ratings: pd.DataFrame, pass_threshold: float = PASS_THRESHOLD,
                good_threshold: float = GOOD_THRESHOLD) -> pd.DataFrame:
    """IOC per indicator with pass/fail; rows ordered like the 13 indicators."""
    df = load_ratings(ratings)
    g = df.groupby("indicator_id")["rating"].agg(ioc="mean", n_experts="size").reset_index()
    g["passed"] = g["ioc"] >= pass_threshold
    g["result"] = [("ดี" if v >= good_threshold else "ผ่าน") if v >= pass_threshold
                   else "ต้องปรับปรุง" for v in g["ioc"]]
    order = {iid: n for n, iid in enumerate(EXPECTED_IDS)}
    g["_o"] = g["indicator_id"].map(order).fillna(len(order))
    return g.sort_values(["_o", "indicator_id"]).drop(columns="_o").reset_index(drop=True)


def apply_ioc(criteria: dict, ioc_table: pd.DataFrame) -> dict:
    """Return a copy of ``criteria`` with ``ioc`` values written in.

    ``status`` becomes "ioc_validated" only if every indicator has an IOC
    value and all pass; otherwise it is "draft_pending_ioc".
    """
    new = copy.deepcopy(criteria)
    values = dict(zip(ioc_table["indicator_id"], ioc_table["ioc"]))
    passed = dict(zip(ioc_table["indicator_id"], ioc_table["passed"]))
    for ind in new["indicators"]:
        if ind["id"] in values:
            ind["ioc"] = round(float(values[ind["id"]]), 2)
    all_ok = all(ind["id"] in values and bool(passed[ind["id"]]) for ind in new["indicators"])
    new["status"] = "ioc_validated" if all_ok else "draft_pending_ioc"
    return new
