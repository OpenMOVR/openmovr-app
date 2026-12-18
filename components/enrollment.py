"""
Enrollment-over-time charts, drawn from the public quarterly timeline.

The snapshot publishes enrollment by disease and calendar quarter, with quarters
combined wherever fewer than 11 participants enrolled, so bins can span more than one
quarter. Cumulative lines are plotted at each bin's end date; new-enrollment bars are
labelled with the bin's period.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from components.theme import BLUE, DISEASE_COLORS


def _frame(rows: list) -> pd.DataFrame:
    df = pd.DataFrame([r for r in rows if r.get("count") is not None])
    if df.empty:
        return df
    df["end"] = pd.to_datetime(df["end"])
    return df.sort_values("end")


def cumulative_chart(timeline: dict, disease: str | None = None, height: int = 400,
                     key: str | None = None):
    rows = timeline.get("by_disease_quarter", [])
    if disease:
        rows = [r for r in rows if r.get("disease") == disease]
    df = _frame(rows)
    if df.empty:
        return
    df["cumulative"] = df.groupby("disease")["count"].cumsum()
    fig = px.line(df, x="end", y="cumulative", color=None if disease else "disease",
                  markers=True, title="Cumulative enrollment",
                  color_discrete_map=DISEASE_COLORS,
                  color_discrete_sequence=[DISEASE_COLORS.get(disease, BLUE)] if disease else None,
                  labels={"end": "", "cumulative": "Participants", "disease": "Disease"},
                  hover_data={"period": True, "count": ":,"})
    fig.update_layout(height=height, legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width="stretch", key=key)


def new_enrollment_chart(timeline: dict, disease: str | None = None, height: int = 400,
                         key: str | None = None):
    if disease:
        rows = [r for r in timeline.get("by_disease_quarter", []) if r.get("disease") == disease]
    else:
        rows = timeline.get("all_diseases_by_quarter", [])
    df = _frame(rows)
    if df.empty:
        return
    title = f"New enrollments by quarter ({disease})" if disease else \
        "New enrollments by quarter (all diseases)"
    fig = px.bar(df, x="period", y="count", title=title,
                 labels={"period": "", "count": "New participants"},
                 color_discrete_sequence=[DISEASE_COLORS.get(disease, BLUE)] if disease else [BLUE])
    fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", key=key)


def timeline_caption(timeline: dict, metadata: dict | None = None) -> str:
    notes = [timeline.get("granularity_note", "")]
    fix = (metadata or {}).get("enrollment_date_corrections") or {}
    n = (fix.get("before_study_start_corrected", 0) or 0) + (fix.get("missing_filled", 0) or 0)
    if n:
        notes.append("Where an enrollment date is missing or before 2019, this chart "
                      "estimates it from the participant's first visit from 2019 on.")
    return " ".join(x for x in notes if x)
