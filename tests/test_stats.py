import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from lpe.stats import (agreement_metrics, compare, condition_effect, icc2, inter_rater,
                       merge_scores, two_way_anova)


def test_agreement_metrics_hand_computed():
    m = agreement_metrics([0, 1, 2, 3], [0, 1, 1, 3])
    # errors 0,0,1,0 -> RMSE sqrt(1/4)=0.5, MAE 0.25
    assert m["RMSE"] == pytest.approx(0.5)
    assert m["MAE"] == pytest.approx(0.25)
    # r = 4.5 / sqrt(5 * 4.75)
    assert m["pearson_r"] == pytest.approx(4.5 / np.sqrt(5 * 4.75))
    assert m["exact_agreement"] == pytest.approx(0.75)
    assert m["adjacent_agreement"] == pytest.approx(1.0)
    assert m["bias"] == pytest.approx(0.25)


def test_exact_agreement_rounds_expert_mean_half_up():
    m = agreement_metrics([2, 1, 3], [1.5, 1.5, 2.4])   # rounded experts: 2, 2, 2
    assert m["exact_agreement"] == pytest.approx(1 / 3)
    assert np.isnan(agreement_metrics([1, 1, 1], [0, 1, 2])["pearson_r"])   # constant -> nan


def test_icc_shrout_fleiss_example():
    # Shrout & Fleiss (1979) Table 2: ICC(2,1)=0.29, ICC(2,k)=0.62
    x = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]
    i21, i2k = icc2(x)
    assert i21 == pytest.approx(0.290, abs=0.001)
    assert i2k == pytest.approx(0.620, abs=0.001)


def _expert_df():
    rows = []
    for plan, fmt, st in [("A", "standard", "5E"), ("B", "nonstandard", "other")]:
        for ind, s1, s2 in [("5E-ENG-1", 3, 2), ("5E-ENG-2", 1, 1), ("TPACK-TK", 0, 1)]:
            if plan == "B":
                s1, s2 = 3 - s1, 3 - s2
            rows += [(plan, fmt, st, ind, "E1", s1), (plan, fmt, st, ind, "E2", s2)]
    return pd.DataFrame(rows, columns=["plan_id", "condition_format", "condition_structure",
                                       "indicator_id", "expert_id", "score"])


def _system_df():
    rows = []
    for plan in ["A", "B"]:
        for ind, s in [("5E-ENG-1", 3), ("5E-ENG-2", 1), ("TPACK-TK", 0)]:
            s = s if plan == "A" else 3 - s
            rows.append((plan, "x", "x", "rag", "m", ind, s, True, "2026-01-01T00:00:00"))
    # an older duplicate run that must be ignored
    rows.append(("A", "x", "x", "rag", "m", "5E-ENG-1", 0, True, "2025-01-01T00:00:00"))
    return pd.DataFrame(rows, columns=["plan_id", "condition_format", "condition_structure", "mode",
                                       "model", "indicator_id", "score", "evidence_verified",
                                       "timestamp"])


def test_merge_and_compare():
    m = merge_scores(_system_df(), _expert_df())
    assert len(m) == 6
    row = m[(m.plan_id == "A") & (m.indicator_id == "5E-ENG-1")].iloc[0]
    assert row.system == 3 and row.expert_mean == 2.5 and row.n_experts == 2
    assert row.condition.startswith("Q1")            # condition comes from the expert file
    out = compare(_system_df(), _expert_df())
    overall = out["overall"].iloc[0]
    # errors: A: .5, 0, -.5 ; B: -.5, 0, .5 -> RMSE = sqrt(4*.25/6), MAE = 2/6
    assert overall["RMSE"] == pytest.approx(np.sqrt(1 / 6))
    assert overall["MAE"] == pytest.approx(1 / 3)
    assert set(out["by_condition"]["condition"]) == {"Q1 มาตรฐาน+5E", "Q4 ไม่มาตรฐาน+อิสระ"}
    assert len(out["by_indicator"]) == 3


def test_missing_columns_raise():
    with pytest.raises(ValueError, match="missing columns"):
        merge_scores(_system_df().drop(columns=["mode"]), _expert_df())


def test_inter_rater():
    ir = inter_rater(_expert_df())
    assert ir["n_experts"] == 2 and ir["n_items_complete"] == 6
    pw = ir["pairwise"].iloc[0]
    e1 = [3, 1, 0, 0, 2, 3]
    e2 = [2, 1, 1, 1, 2, 2]
    assert pw["pearson_r"] == pytest.approx(sps.pearsonr(e1, e2)[0])
    assert pw["exact_agreement"] == pytest.approx(2 / 6)


def _anova_data():
    data = {("standard", "5E"): [0, 1], ("standard", "other"): [1, 2],
            ("nonstandard", "5E"): [1, 1], ("nonstandard", "other"): [2, 3]}
    rows = [(f, s, f"{f}+{s}", y) for (f, s), ys in data.items() for y in ys]
    return pd.DataFrame(rows, columns=["condition_format", "condition_structure", "condition", "abs_error"])


def test_two_way_anova_balanced_hand_computed():
    # hand computation: SS_A=1.125, SS_B=3.125, SS_AB=0.125, SS_E=1.5 (df 4, MSE .375)
    t = two_way_anova(_anova_data()).set_index("source")
    assert t.loc["condition_format", "SS"] == pytest.approx(1.125)
    assert t.loc["condition_structure", "SS"] == pytest.approx(3.125)
    assert t.loc["condition_format:condition_structure", "SS"] == pytest.approx(0.125)
    assert t.loc["Residual", "SS"] == pytest.approx(1.5) and t.loc["Residual", "df"] == 4
    assert t.loc["condition_format", "F"] == pytest.approx(3.0)
    assert t.loc["condition_structure", "F"] == pytest.approx(3.125 / 0.375)
    assert t.loc["condition_format", "p_value"] == pytest.approx(sps.f.sf(3.0, 1, 4))


def test_condition_effect_kruskal():
    d = _anova_data()
    d["plan_id"] = range(len(d))
    out = condition_effect(d, level="indicator")
    groups = [g["abs_error"].to_numpy() for _, g in d.groupby("condition")]
    assert out["kruskal"]["H"] == pytest.approx(sps.kruskal(*groups).statistic)
    assert out["anova"] is not None
    assert two_way_anova(d[d.condition_structure == "5E"]) is None   # one level only
