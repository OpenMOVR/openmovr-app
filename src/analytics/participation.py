"""
Participation history, classified from each participant's own records.

The `usndr` flag on Demographics_MainData is wrong in both directions (KNOWN_ISSUES
SCHEMA-018): some participants carry it with no USNDR-era visits, and some long-followed
USNDR participants lack it. This module classifies every participant from their
enrollment date and visit dates instead, and reports where that disagrees with the flag.

It is read-only and additive. get_base_cohort() still defines the default cohort by the
flag, so nothing published changes because this module exists. Switching the default
cohort to these groups is a separate, deliberate decision.

Groups (STUDY_START = 2019-01-01, decided 2026-12-02 by the MOVR leads). Everything
dated before 2019, including November and December 2018, is treated as USNDR-protocol
data. It belongs in the MOVR Data Hub only for participants who also have data from 2019
on, which is what `in_data_hub` marks.

    new_data_hub    visits on or after STUDY_START, none before      -> in the Data Hub
    carried_over    visits both before and on or after STUDY_START   -> in the Data Hub
    usndr_only      visits before STUDY_START, none on or after      -> not in the Data Hub
    no_visits       no dated visit at all                            -> not in the Data Hub

Evidence columns travel with the group so any single classification can be checked.
`unclear` marks a classification that hangs on one visit that may be a date typo: a
single pre-start visit a year before the first in-study visit or the enrollment date, or
a single visit a year before the enrollment date.
"""

from __future__ import annotations

import pandas as pd

STUDY_START = pd.Timestamp("2019-01-01")
DATA_CUTOFF = pd.Timestamp("2025-04-01")

GROUPS = ["new_data_hub", "carried_over", "usndr_only", "no_visits"]
# The flag value each group implies, for the agreement check.
EXPECTED_FLAG = {"new_data_hub": False, "carried_over": True, "usndr_only": True}


def _is_year_off(a: pd.Timestamp, b: pd.Timestamp, tol_days: int = 3) -> bool:
    """True when two dates are one year apart on (nearly) the same month and day."""
    if pd.isna(a) or pd.isna(b):
        return False
    return abs(abs((b - a).days) - 365) <= tol_days or abs(abs((b - a).days) - 366) <= tol_days


def classify_participation(demographics: pd.DataFrame,
                           encounters: pd.DataFrame) -> pd.DataFrame:
    """
    One row per participant: group, evidence, and flag agreement.

    demographics needs FACPATID, enroldt and usndr; encounters needs FACPATID and
    encntdt. Pass the full extract (include_usndr=True), or flag disagreements in the
    excluded direction cannot be seen.
    """
    demo = demographics.drop_duplicates("FACPATID").set_index("FACPATID")
    enrol = pd.to_datetime(demo["enroldt"], errors="coerce", format="mixed")
    flag = demo["usndr"].astype(str).str.strip().str.lower().eq("true")

    visits = encounters[["FACPATID"]].assign(
        _t=pd.to_datetime(encounters["encntdt"], errors="coerce", format="mixed")
    ).dropna(subset=["_t"])
    pre = visits[visits["_t"] < STUDY_START].groupby("FACPATID")["_t"]
    post = visits[visits["_t"] >= STUDY_START].groupby("FACPATID")["_t"]

    out = pd.DataFrame(index=demo.index)
    out["usndr_flag"] = flag
    out["enrollment_date"] = enrol
    out["visits_before_start"] = pre.size().reindex(out.index).fillna(0).astype(int)
    out["visits_from_start"] = post.size().reindex(out.index).fillna(0).astype(int)
    out["first_visit"] = visits.groupby("FACPATID")["_t"].min().reindex(out.index)
    out["last_visit_before_start"] = pre.max().reindex(out.index)
    out["first_visit_from_start"] = post.min().reindex(out.index)
    out["last_visit"] = visits.groupby("FACPATID")["_t"].max().reindex(out.index)

    b, a = out["visits_before_start"] > 0, out["visits_from_start"] > 0
    out["group"] = "no_visits"
    out.loc[a & ~b, "group"] = "new_data_hub"
    out.loc[a & b, "group"] = "carried_over"
    out.loc[~a & b, "group"] = "usndr_only"

    out["in_data_hub"] = out["group"].isin(["new_data_hub", "carried_over"])
    out["enrollment_date_valid"] = enrol.ge(STUDY_START) & enrol.lt(DATA_CUTOFF)

    # A classification that rests on a single visit which may be a year typo: one
    # pre-start visit sitting a year before the first in-study visit or the enrollment
    # date (the pattern behind the SCHEMA-017 errors).
    single_pre = out["visits_before_start"].eq(1)
    typo_shape = [
        _is_year_off(lp, fv) or _is_year_off(lp, en)
        for lp, fv, en in zip(out["last_visit_before_start"],
                              out["first_visit_from_start"], enrol)
    ]
    unclear = single_pre & pd.Series(typo_shape, index=out.index)
    # Or: exactly one visit before the enrollment date, a year before it.
    v = visits.join(enrol.rename("_en"), on="FACPATID")
    before_enrol = v[v["_t"] < v["_en"]].groupby("FACPATID")["_t"]
    n_before = before_enrol.size().reindex(out.index).fillna(0).astype(int)
    last_before = before_enrol.max().reindex(out.index)
    lone_early = n_before.eq(1) & pd.Series(
        [_is_year_off(lb, en) for lb, en in zip(last_before, enrol)], index=out.index)
    out["visits_before_enrollment"] = n_before
    out["unclear"] = unclear | lone_early
    out["enrollment_year_off_first_visit"] = [
        _is_year_off(en, fv) for en, fv in zip(enrol, out["first_visit"])
    ]

    expected = out["group"].map(EXPECTED_FLAG)
    out["flag_agrees"] = expected.isna() | (expected == out["usndr_flag"])
    return out


def summarize(classified: pd.DataFrame) -> dict:
    """Aggregate counts only. Internal: small cells are NOT suppressed here."""
    c = classified
    table = pd.crosstab(c["group"], c["usndr_flag"].map({True: "flagged", False: "not flagged"}))
    table = table.reindex(GROUPS).fillna(0).astype(int)
    return {
        "participants": int(len(c)),
        "in_data_hub": int(c["in_data_hub"].sum()),
        "group_by_flag": table.to_dict(orient="index"),
        "flag_disagreements": int((~c["flag_agrees"]).sum()),
        "unclear": int(c["unclear"].sum()),
        "enrollment_date_invalid_or_missing": int((~c["enrollment_date_valid"]).sum()),
        "enrollment_year_off_first_visit": int(c["enrollment_year_off_first_visit"].sum()),
    }
