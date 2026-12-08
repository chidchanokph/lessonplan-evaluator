"""System-vs-expert agreement statistics (proposal section 3.6).

Inputs (CSV, see SPEC.md)
    system results: plan_id,condition_format,condition_structure,mode,model,indicator_id,score,evidence_verified,timestamp
    expert scores:  plan_id,condition_format,condition_structure,indicator_id,expert_id,score

Definitions used here
    * The expert reference score of a plan x indicator is the MEAN over experts.
    * error = system - expert_mean;  RMSE = sqrt(mean(error^2));  MAE = mean(|error|).
    * Pearson r (two-sided p) between system scores and expert means.
    * exact agreement    = share where system == round(expert_mean)   (0.5 rounds up)
      adjacent agreement = share where |system - round(expert_mean)| <= 1
    * If a plan x indicator x mode x model was run several times, the latest run is used.
    * Condition effect on |error|: Kruskal-Wallis across the 4 conditions (no
      normality assumption) and a two-way ANOVA format x structure with
      Type II sums of squares (works for unbalanced data).
    * Inter-rater agreement: pairwise Pearson r between experts, and
      ICC(2,1) / ICC(2,k) (two-way random, absolute agreement; Shrout & Fleiss 1979).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

EXPERT_COLUMNS = ["plan_id", "condition_format", "condition_structure", "indicator_id",
                  "expert_id", "score"]
SYSTEM_COLUMNS = ["plan_id", "condition_format", "condition_structure", "mode", "model",
                  "indicator_id", "score", "evidence_verified", "timestamp"]
CONDITION_LABELS = {
    ("standard", "5E"): "Q1 มาตรฐาน+5E",
    ("nonstandard", "5E"): "Q2 ไม่มาตรฐาน+5E",
    ("standard", "other"): "Q3 มาตรฐาน+อิสระ",
    ("nonstandard", "other"): "Q4 ไม่มาตรฐาน+อิสระ",
}


# ------------------------------------------------------------------ loading / merging
def _require(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing} (expected {cols})")


def _clean_common(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ("plan_id", "indicator_id", "condition_format", "condition_structure"):
        df[c] = df[c].astype(str).str.strip()
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    return df


def load_expert_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the expert CSV; rows without a score are dropped."""
    _require(df, EXPERT_COLUMNS, "expert scores")
    df = _clean_common(df)
    df["expert_id"] = df["expert_id"].astype(str).str.strip()
    df = df.dropna(subset=["score"])
    if ((df["score"] < 0) | (df["score"] > 3)).any():
        raise ValueError("expert scores: score must be within 0..3")
    return df


def load_system_results(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the system CSV; keep the latest run per plan x indicator x mode x model."""
    _require(df, SYSTEM_COLUMNS, "system results")
    df = _clean_common(df)
    df["mode"] = df["mode"].astype(str).str.strip()
    df["model"] = df["model"].astype(str).str.strip()
    df = df.dropna(subset=["score"]).sort_values("timestamp", kind="stable")
    return df.drop_duplicates(["plan_id", "indicator_id", "mode", "model"], keep="last")


def aggregate_experts(expert_df: pd.DataFrame) -> pd.DataFrame:
    """Mean (and SD, count) of expert scores per plan x indicator."""
    g = expert_df.groupby(["plan_id", "indicator_id"], as_index=False)
    return g.agg(condition_format=("condition_format", "first"),
                 condition_structure=("condition_structure", "first"),
                 expert_mean=("score", "mean"), expert_sd=("score", "std"),
                 n_experts=("score", "size"))


def round_half_up(x):
    return np.floor(np.asarray(x, dtype=float) + 0.5)


def merge_scores(system_df: pd.DataFrame, expert_df: pd.DataFrame) -> pd.DataFrame:
    """One row per plan x indicator x mode x model with system and expert scores.

    The 2x2 condition is taken from the expert file (the research design).
    """
    sys_df = load_system_results(system_df)
    exp = aggregate_experts(load_expert_scores(expert_df))
    m = sys_df.drop(columns=["condition_format", "condition_structure"]).merge(
        exp, on=["plan_id", "indicator_id"], how="inner")
    m = m.rename(columns={"score": "system"})
    m["condition"] = [CONDITION_LABELS.get((f, s), f"{f}+{s}")
                      for f, s in zip(m["condition_format"], m["condition_structure"])]
    m["error"] = m["system"] - m["expert_mean"]
    m["abs_error"] = m["error"].abs()
    m["expert_rounded"] = round_half_up(m["expert_mean"])
    return m


# ------------------------------------------------------------------------- metrics
def agreement_metrics(system, expert) -> dict:
    """RMSE, MAE, Pearson r (+p), exact/adjacent agreement for paired scores."""
    s = np.asarray(system, dtype=float)
    e = np.asarray(expert, dtype=float)
    n = len(s)
    if n == 0:
        return {"n": 0}
    err = s - e
    e_round = round_half_up(e)
    r = p = np.nan
    if n >= 3 and np.std(s) > 0 and np.std(e) > 0:
        r, p = sps.pearsonr(s, e)
    return {
        "n": n,
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(np.mean(np.abs(err))),
        "pearson_r": float(r), "p_value": float(p),
        "exact_agreement": float(np.mean(s == e_round)),
        "adjacent_agreement": float(np.mean(np.abs(s - e_round) <= 1)),
        "bias": float(np.mean(err)),
        "mean_system": float(np.mean(s)), "mean_expert": float(np.mean(e)),
    }


def metrics_by(merged: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """agreement_metrics for every group of ``by`` columns."""
    rows = []
    for key, g in merged.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **agreement_metrics(g["system"], g["expert_mean"])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------- inter-rater agreement
def icc2(matrix) -> tuple[float, float]:
    """ICC(2,1) and ICC(2,k) for an n_targets x k_raters matrix without gaps."""
    x = np.asarray(matrix, dtype=float)
    n, k = x.shape
    if n < 2 or k < 2:
        return np.nan, np.nan
    grand = x.mean()
    ss_rows = k * np.sum((x.mean(axis=1) - grand) ** 2)
    ss_cols = n * np.sum((x.mean(axis=0) - grand) ** 2)
    ss_err = np.sum((x - grand) ** 2) - ss_rows - ss_cols
    msr, msc = ss_rows / (n - 1), ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    icc21 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    icc2k = (msr - mse) / (msr + (msc - mse) / n)
    return float(icc21), float(icc2k)


def inter_rater(expert_df: pd.DataFrame) -> dict:
    """Pairwise Pearson / exact agreement between experts and ICC(2,1), ICC(2,k)."""
    df = load_expert_scores(expert_df)
    wide = df.pivot_table(index=["plan_id", "indicator_id"], columns="expert_id",
                          values="score", aggfunc="mean")
    raters = list(wide.columns)
    pairs = []
    for i, a in enumerate(raters):
        for b in raters[i + 1:]:
            both = wide[[a, b]].dropna()
            r = np.nan
            if len(both) >= 3 and both[a].std() > 0 and both[b].std() > 0:
                r = sps.pearsonr(both[a], both[b])[0]
            pairs.append({"expert_a": a, "expert_b": b, "n": len(both), "pearson_r": float(r),
                          "exact_agreement": float((both[a] == both[b]).mean()) if len(both) else np.nan})
    complete = wide.dropna()
    icc21, icc2k = icc2(complete.to_numpy()) if len(raters) >= 2 else (np.nan, np.nan)
    return {"pairwise": pd.DataFrame(pairs), "n_experts": len(raters),
            "n_items_complete": len(complete), "ICC(2,1)": icc21, "ICC(2,k)": icc2k,
            "mean_pairwise_r": float(np.nanmean([p["pearson_r"] for p in pairs])) if pairs
            and not all(np.isnan(p["pearson_r"]) for p in pairs) else np.nan}


# ----------------------------------------------------------------- condition effect
def _rss(y: np.ndarray, X: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(np.sum((y - X @ beta) ** 2))


def two_way_anova(df: pd.DataFrame, y: str = "abs_error", a: str = "condition_format",
                  b: str = "condition_structure") -> pd.DataFrame | None:
    """Two-way ANOVA (A, B, A:B) with Type II sums of squares via nested OLS fits.

    Both factors must have exactly 2 levels. Returns None if not estimable.
    """
    d = df[[y, a, b]].dropna()
    if d[a].nunique() != 2 or d[b].nunique() != 2:
        return None
    yv = d[y].to_numpy(float)
    xa = (d[a] == sorted(d[a].unique())[0]).to_numpy(float)
    xb = (d[b] == sorted(d[b].unique())[0]).to_numpy(float)
    one = np.ones_like(yv)
    X_a, X_b = np.c_[one, xa], np.c_[one, xb]
    X_ab = np.c_[one, xa, xb]
    X_full = np.c_[one, xa, xb, xa * xb]
    df_res = len(yv) - np.linalg.matrix_rank(X_full)
    if df_res <= 0:
        return None
    rss_full = _rss(yv, X_full)
    mse = rss_full / df_res
    ss = {a: _rss(yv, X_b) - _rss(yv, X_ab),            # A after B
          b: _rss(yv, X_a) - _rss(yv, X_ab),            # B after A
          f"{a}:{b}": _rss(yv, X_ab) - rss_full}
    rows = []
    for src, s in ss.items():
        f = s / mse if mse > 0 else np.nan
        rows.append({"source": src, "SS": s, "df": 1, "F": f,
                     "p_value": float(sps.f.sf(f, 1, df_res)) if mse > 0 else np.nan})
    rows.append({"source": "Residual", "SS": rss_full, "df": df_res, "F": np.nan, "p_value": np.nan})
    return pd.DataFrame(rows)


def condition_effect(merged: pd.DataFrame, level: str = "indicator") -> dict:
    """Does |error| differ across the 4 conditions?

    level="indicator": each plan x indicator is one observation (more data, but
    the 13 indicators of one plan are not independent);
    level="plan": mean |error| per plan is one observation (independent, small n).
    Returns {"level", "data", "kruskal": {...}|None, "anova": DataFrame|None}.
    """
    d = merged
    if level == "plan":
        d = (merged.groupby(["plan_id", "condition_format", "condition_structure", "condition"],
                            as_index=False)["abs_error"].mean())
    groups = [g["abs_error"].to_numpy() for _, g in d.groupby("condition")]
    kw = None
    if len(groups) >= 2 and all(len(g) > 0 for g in groups):
        try:
            h, p = sps.kruskal(*groups)
            kw = {"H": float(h), "p_value": float(p), "k_groups": len(groups),
                  "n": int(sum(len(g) for g in groups))}
        except ValueError:      # e.g. all values identical
            kw = None
    return {"level": level, "data": d, "kruskal": kw, "anova": two_way_anova(d)}


def compare(system_df: pd.DataFrame, expert_df: pd.DataFrame) -> dict:
    """All tables for the comparison page."""
    m = merge_scores(system_df, expert_df)
    return {
        "merged": m,
        "overall": metrics_by(m, ["mode", "model"]),
        "by_condition": metrics_by(m, ["mode", "condition"]),
        "by_indicator": metrics_by(m, ["mode", "indicator_id"]),
    }
