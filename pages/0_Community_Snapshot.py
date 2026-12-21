"""
Community Snapshot Page

Study-wide demographics, health insurance coverage and minimum diagnosis
elements across all seven disease types in the MOVR Data Hub Study.

This page exists so that aggregate community-level figures -- health
insurance coverage in particular -- can be cited from a stable public
source. Every figure is pre-computed and fully aggregated; no
individual-level data is connected or displayed.
"""

import sys
from pathlib import Path

# Add app root to path FIRST (before other imports)
app_dir = Path(__file__).parent.parent
sys.path.insert(0, str(app_dir))

from datetime import date

import json
import pandas as pd
import plotly.express as px
from components.theme import SEQUENTIAL as _SEQ  # also registers the chart template
import streamlit as st

from api import StatsAPI
from components.sidebar import (
    inject_global_css, render_sidebar_footer, render_page_footer,
    render_page_header,
)
from components.tables import static_table
from components.overview_sections import render_followup, render_clinical_data
from components.tables import display_disease_table
from utils.cache import get_cached_snapshot
from config.settings import (
    APP_VERSION, PAGE_ICON, STUDY_NAME, STUDY_FULL_NAME, STUDY_START,
    USNDR_DEFINITION, USNDR_CAVEAT, RETROSPECTIVE_NOTE, VERSION_LABEL, DATA_CITATION,
)

_logo_path = app_dir / "assets" / "openmovr-mark-512.png"

st.set_page_config(
    page_title="Community Snapshot - OpenMOVR App",
    page_icon=str(_logo_path) if _logo_path.exists() else PAGE_ICON,
    layout="wide",
)

inject_global_css()
render_sidebar_footer()

render_page_header(
    "Community Snapshot",
    "The figures to cite, across all seven disease types, each with its method",
)

# --------------------------------------------------------------------------
# Load
# --------------------------------------------------------------------------

try:
    profile = StatsAPI.get_community_profile()
    snapshot_meta = StatsAPI.get_snapshot_metadata()
except FileNotFoundError as exc:
    st.error(f"Statistics snapshot not available.\n\n{exc}")
    st.stop()

if not profile:
    st.error(
        "The community profile is missing from the statistics snapshot. "
        "Regenerate it with `python scripts/generate_stats_snapshot.py`."
    )
    st.stop()

cohort = profile.get("cohort", {})
demographics = profile.get("demographics", {})
insurance = profile.get("health_insurance", {})
diagnosis = profile.get("diagnosis_minimum", {})

overall = insurance.get("overall", {})
measures = overall.get("measures", {})

generated = str(snapshot_meta.get("generated_timestamp", ""))[:10]


def _fmt_measure(key: str) -> str:
    """Format one derived insurance measure, honoring suppression."""
    m = measures.get(key)
    if not m:
        return "n/a"
    if m.get("suppressed"):
        return "suppressed"
    return f"{m['pct_of_responders']}%"


def _measure_n(key: str) -> str:
    m = measures.get(key)
    if not m or m.get("suppressed"):
        return ""
    return f"n = {m['count']:,}"


# --------------------------------------------------------------------------
# What this page covers
# --------------------------------------------------------------------------

st.caption(
    f"{cohort.get('participants', 0):,} participants, "
    f"{len(cohort.get('diseases', []))} disease types "
    f"({', '.join(cohort.get('diseases', []))}), "
    f"{cohort.get('facilities', 0)} clinical sites, {STUDY_FULL_NAME}. Enrollment "
    f"{STUDY_START} to {cohort.get('enrollment_last', 'n/a')}. Participants also followed "
    f"under USNDR carry their linked USNDR visits. "
    f"Cohort: {cohort.get('cohort_definition', '')} (see Methods)."
)

# --------------------------------------------------------------------------
# Frequently requested figures (index)
# --------------------------------------------------------------------------

ambulatory = StatsAPI.get_ambulatory_profile()
_amb_by = {b["disease"]: b for b in ambulatory.get("diseases", [])}


def _not_amb_pct(disease: str) -> str:
    """Share of assessed participants not ambulatory, or '' if unavailable."""
    b = _amb_by.get(disease, {})
    for row in b.get("status_latest", []):
        if row["label"] == "Not ambulatory" and row.get("pct_of_assessed") is not None:
            return f"{int(row['pct_of_assessed'] + 0.5)}%"  # round half up, as in the table
    return ""


_excl_als = None
for _e in insurance.get("by_group", []):
    if _e.get("group") == "Muscular dystrophies, SMA and Pompe disease":
        _excl_als = _e.get("measures", {}).get("medicaid", {}).get("pct_of_responders")

_full = get_cached_snapshot()
_n_part = _full.get("enrollment", {}).get("total_patients", 0)
_n_visits = _full.get("longitudinal", {}).get("total_encounters", 0)
_cards = [
    (
        "Enrollment and follow-up",
        f"{_n_part:,} participants by disease, {_n_visits:,} clinic visits, "
        "enrollment over time and retention",
        "overview",
    ),
    (
        "Health insurance",
        f"{_fmt_measure('medicaid')} on Medicaid overall"
        + (f", {_excl_als}% excluding ALS" if _excl_als is not None else ""),
        "insurance",
    ),
]
if ambulatory:
    _amb_line = ", ".join(
        f"{d} {_not_amb_pct(d)}" for d in ("DMD", "SMA", "ALS") if _not_amb_pct(d)
    )
    _cards.append((
        "Ambulatory status",
        f"Not ambulatory at last visit: {_amb_line}",
        "ambulatory",
    ))
_cards += [
    ("Demographics", "Sex, race and ethnicity, age at enrollment, education, employment",
     "demographics"),
    ("Diagnosis", "Age at diagnosis and genetic confirmation by disease", "diagnosis"),
    ("Clinical data available", "Medications, hospitalizations, genetic testing and the "
     "clinical domains collected", "clinical"),
]

TOPICS = {
    "overview": "Enrollment and follow-up",
    "insurance": "Health insurance",
    "ambulatory": "Ambulatory status",
    "demographics": "Demographics",
    "diagnosis": "Diagnosis",
    "clinical": "Clinical data available",
}
if not ambulatory:
    TOPICS.pop("ambulatory")
    _cards = [c for c in _cards if c[2] != "ambulatory"]

_qp_topic = st.query_params.get("topic", "overview")
if _qp_topic not in TOPICS:
    _qp_topic = "overview"

st.subheader("Choose a topic")
st.caption("Each topic gives the full breakdown, its method and how to cite it. "
           "The topic is part of the page address, so a figure can be linked to directly.")


def _card(title: str, line: str, key: str) -> str:
    active = key == _qp_topic
    border = "#485cc7" if active else "#e2e6ee"
    bg = "#eef1fb" if active else "#fff"
    return f"""<a href="?topic={key}" target="_self" style="text-decoration:none;">
    <div style="border:1px solid {border}; border-top:3px solid #485cc7;
    border-radius:6px; padding:12px 14px; height:100%; background:{bg};">
    <div style="font-weight:600; color:#10265a; margin-bottom:4px;">{title}</div>
    <div style="color:#3a4357; font-size:0.88em; line-height:1.45;">{line}</div>
    </div></a>"""


st.markdown(
    f"""<div style="display:grid; grid-template-columns:repeat(3,minmax(0,1fr));
    gap:12px; margin-bottom:1rem;">{"".join(_card(*c) for c in _cards)}</div>""",
    unsafe_allow_html=True,
)


def render_insurance():
    # --------------------------------------------------------------------------
    # Key measures
    # --------------------------------------------------------------------------

    st.header("Health Insurance Coverage")

    st.markdown(
        f"Of {overall.get('participants', 0):,} participants, "
        f"**{overall.get('responders', 0):,}** reported at least one identifiable "
        f"insurance type at enrollment. The percentages below use that figure as "
        f"the denominator. Participants may report more than one insurance type, "
        f"so categories sum to more than 100%."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Medicaid", _fmt_measure("medicaid"), _measure_n("medicaid"),
              delta_color="off")
    c2.metric("Medicare", _fmt_measure("medicare"), _measure_n("medicare"),
              delta_color="off")
    c3.metric("Any public coverage", _fmt_measure("any_public"),
              _measure_n("any_public"), delta_color="off")
    c4.metric("Private or group", _fmt_measure("private_or_group"),
              _measure_n("private_or_group"), delta_color="off")

    c5, c6 = st.columns(2)
    c5.metric("Medicaid and Medicare (dual)",
              _fmt_measure("medicaid_and_medicare"),
              _measure_n("medicaid_and_medicare"), delta_color="off")
    c6.metric("No insurance / self-pay", _fmt_measure("uninsured_self_pay"),
              _measure_n("uninsured_self_pay"), delta_color="off")

    st.caption(
        "\"Any public coverage\" counts participants reporting Medicaid, Medicare, "
        "or Veterans Administration / military insurance."
    )

    st.warning(
        "**Read the disease and age breakdowns before citing a single figure.** "
        "The insurance mix differs sharply across the community. ALS accounts for "
        "roughly half of all participants and is predominantly Medicare-covered, "
        "while the pediatric-onset conditions are predominantly Medicaid-covered. "
        "A study-wide percentage describes the registry as a whole, not any one "
        "disease population or age group."
    )

    def _render_overall():

        categories = overall.get("categories", [])

        if categories:
            left, right = st.columns([3, 2])

            with left:
                chart_rows = [c for c in categories if not c.get("suppressed")]
                if chart_rows:
                    chart_df = pd.DataFrame({
                        "Insurance type": [c["label"] for c in chart_rows],
                        "Participants": [c["count"] for c in chart_rows],
                        "Percent": [c["pct_of_responders"] for c in chart_rows],
                    })
                    fig = px.bar(
                        chart_df,
                        x="Participants",
                        y="Insurance type",
                        orientation="h",
                        text="Percent",
                        color="Participants",
                        color_continuous_scale=_SEQ,
                        title="Reported insurance type, all participants",
                    )
                    fig.update_traces(texttemplate="%{text}%", textposition="outside")
                    fig.update_layout(
                        height=max(350, len(chart_rows) * 48),
                        showlegend=False,
                        coloraxis_showscale=False,
                        yaxis=dict(categoryorder="total ascending", title=""),
                        xaxis_title="Participants reporting",
                        margin=dict(r=80),
                    )
                    st.plotly_chart(fig, width="stretch")

            with right:
                table_df = pd.DataFrame([
                    {
                        "Insurance type": c["label"],
                        "Participants": f"{c['count']:,}",
                        "% of responders": f"{c['pct_of_responders']}%",
                    }
                    for c in categories
                ])
                static_table(table_df)
                st.caption(
                    f"Denominator: {overall.get('responders', 0):,} participants who "
                    f"reported an identifiable insurance type. "
                    f"{overall.get('no_informative_response', 0):,} answered only "
                    f"\"Unknown\" or \"Not Reported\" and are excluded."
                )


    # --------------------------------------------------------------------------
    # By disease and by age band
    # --------------------------------------------------------------------------


    def _group_entry(name: str) -> dict:
        for e in insurance.get("by_group", []):
            if e.get("group") == name:
                return e
        return {}


    def _group_pct(name: str):
        e = _group_entry(name)
        m = e.get("measures", {}).get("medicaid", {})
        return m.get("pct_of_responders", "n/a")


    def _group_n(name: str):
        e = _group_entry(name)
        return f"{e.get('responders', 0):,}"


    def _measure_cell(entry: dict, key: str) -> str:
        m = entry.get("measures", {}).get(key)
        if not m:
            return "n/a"
        if m.get("suppressed"):
            return "suppressed"
        return f"{m['pct_of_responders']}% ({m['count']:,})"


    tab_overall, tab_group, tab_disease, tab_age, tab_method, tab_cite = st.tabs(
        ["All participants", "By disease group", "By disease", "By age at enrollment",
         "Methods", "How to cite"]
    )

    with tab_overall:
        _render_overall()

    with tab_group:
        by_group = insurance.get("by_group", [])
        if not by_group:
            st.info("No disease-group insurance data in this snapshot.")
        else:
            st.markdown(
                "ALS is roughly half of the registry, is adult-onset, and is "
                "predominantly Medicare-covered. A study-wide percentage is "
                "therefore driven by ALS and describes the other six conditions "
                "poorly. These groupings let a figure be cited against the "
                "population it actually describes."
            )
            rows = [
                {
                    "Group": e.get("group", ""),
                    "Definition": e.get("definition", ""),
                    "Participants": f"{e.get('participants', 0):,}",
                    "Reported insurance": f"{e.get('responders', 0):,}",
                    "Medicaid": _measure_cell(e, "medicaid"),
                    "Medicare": _measure_cell(e, "medicare"),
                    "Any public": _measure_cell(e, "any_public"),
                    "Private or group": _measure_cell(e, "private_or_group"),
                }
                for e in by_group
            ]
            static_table(pd.DataFrame(rows))
            st.caption(
                "Percentages are of participants within that group who reported "
                "an identifiable insurance type, shown with the underlying count. "
                "Groups overlap: Duchenne, Becker and SMA are a subset of the "
                "non-ALS group."
            )
            st.download_button(
                "Download insurance by disease group (CSV)",
                pd.DataFrame(rows).to_csv(index=False),
                file_name="movr_insurance_by_disease_group.csv",
                mime="text/csv",
            )

    with tab_disease:
        by_disease = insurance.get("by_disease", [])
        if not by_disease:
            st.info("No per-disease insurance data in this snapshot.")
        else:
            rows = [
                {
                    "Disease": e.get("disease", ""),
                    "Participants": f"{e.get('participants', 0):,}",
                    "Reported insurance": f"{e.get('responders', 0):,}",
                    "Medicaid": _measure_cell(e, "medicaid"),
                    "Medicare": _measure_cell(e, "medicare"),
                    "Any public": _measure_cell(e, "any_public"),
                    "Private or group": _measure_cell(e, "private_or_group"),
                }
                for e in by_disease
            ]
            static_table(pd.DataFrame(rows))
            st.caption(
                "Percentages are of participants within that disease who reported "
                "an identifiable insurance type, shown with the underlying count. "
                "Participants may report more than one type."
            )

            chart_rows = [
                {
                    "Disease": e.get("disease", ""),
                    "Medicaid": e["measures"]["medicaid"]["pct_of_responders"],
                    "Medicare": e["measures"]["medicare"]["pct_of_responders"],
                    "Private or group":
                        e["measures"]["private_or_group"]["pct_of_responders"],
                }
                for e in by_disease
                if e.get("measures")
            ]
            if chart_rows:
                melted = pd.DataFrame(chart_rows).melt(
                    id_vars="Disease", var_name="Insurance type",
                    value_name="Percent",
                )
                fig = px.bar(
                    melted,
                    x="Disease",
                    y="Percent",
                    color="Insurance type",
                    barmode="group",
                    title="Insurance coverage by disease "
                          "(% of participants reporting insurance)",
                )
                fig.update_layout(height=430, yaxis_title="% of responders",
                                  xaxis_title="")
                st.plotly_chart(fig, width="stretch")

            st.download_button(
                "Download insurance by disease (CSV)",
                pd.DataFrame(rows).to_csv(index=False),
                file_name="movr_insurance_by_disease.csv",
                mime="text/csv",
            )

    with tab_age:
        by_age = insurance.get("by_age_band", [])
        if not by_age:
            st.info("No age-band insurance data in this snapshot.")
        else:
            rows = [
                {
                    "Age at enrollment": e.get("band", ""),
                    "Participants": f"{e.get('participants', 0):,}",
                    "Reported insurance": f"{e.get('responders', 0):,}",
                    "Medicaid": _measure_cell(e, "medicaid"),
                    "Medicare": _measure_cell(e, "medicare"),
                    "Any public": _measure_cell(e, "any_public"),
                    "Private or group": _measure_cell(e, "private_or_group"),
                }
                for e in by_age
            ]
            static_table(pd.DataFrame(rows))
            st.caption(
                "Age is calculated at the date of enrollment, not as of today. "
                "Participants enrolled as children may since have reached "
                "adulthood, and coverage may have changed accordingly."
            )

            chart_rows = [
                {
                    "Age at enrollment": e.get("band", ""),
                    "Medicaid": e["measures"]["medicaid"]["pct_of_responders"],
                    "Medicare": e["measures"]["medicare"]["pct_of_responders"],
                    "Private or group":
                        e["measures"]["private_or_group"]["pct_of_responders"],
                }
                for e in by_age
                if e.get("measures")
            ]
            if chart_rows:
                melted = pd.DataFrame(chart_rows).melt(
                    id_vars="Age at enrollment", var_name="Insurance type",
                    value_name="Percent",
                )
                fig = px.bar(
                    melted,
                    x="Age at enrollment",
                    y="Percent",
                    color="Insurance type",
                    barmode="group",
                    title="Insurance coverage by age at enrollment "
                          "(% of participants reporting insurance)",
                )
                fig.update_layout(height=430, yaxis_title="% of responders",
                                  xaxis_title="")
                st.plotly_chart(fig, width="stretch")

            st.download_button(
                "Download insurance by age band (CSV)",
                pd.DataFrame(rows).to_csv(index=False),
                file_name="movr_insurance_by_age_band.csv",
                mime="text/csv",
            )

    with tab_method:
        st.markdown(
            f"""
    **Source field.** `{insurance.get('field', 'hltin')}` --
    "{insurance.get('question_label', 'Health insurance type')}",
    {insurance.get('collected', 'self-reported at enrollment').lower()}.

    **Multi-select.** Participants may select more than one insurance type, so
    category percentages sum to more than 100%. A participant reporting both
    Medicaid and private insurance is counted in both rows.

    **Denominator.** {insurance.get('denominator_note', '')}

    **Small cells.** {insurance.get('small_cell_policy', '')} This follows HIPAA
    de-identification practice and means some categories show as "suppressed"
    rather than a count.

    **Point in time.** Coverage is recorded at enrollment. The study began
    {STUDY_START} and enrollment ran to {cohort.get('enrollment_last', 'n/a')}, so these
    figures describe coverage at the time each participant joined the registry,
    not current coverage.

    **Data from before 2019.** {RETROSPECTIVE_NOTE}

    **Cohort.** {cohort.get('cohort_definition', '')}. The same cohort is used
    for every figure published in this app. {USNDR_DEFINITION} {USNDR_CAVEAT}

    **Not a prevalence estimate.** MOVR is a clinic-based registry of participants
    enrolled at {cohort.get('facilities', 0)} participating neuromuscular centers.
    It is not a probability sample of everyone in the United States living with
    these conditions, and these percentages should not be read as national
    prevalence estimates.
            """
        )


    with tab_cite:
        accessed = date.today().strftime("%B %d, %Y").replace(" 0", " ")
        st.markdown(
            f"""
    Suggested citation:

    > OpenMOVR Initiative. *Community Snapshot: MDA {STUDY_NAME} Study.*
    > OpenMOVR App {VERSION_LABEL}. Statistics generated {generated}.
    > Accessed {accessed}.

    The data behind it:

    > {DATA_CITATION}

    When citing a specific figure, always name the population and the
    denominator, because the insurance mix differs sharply between disease
    groups. Both of the following are accurate and they are not
    interchangeable:

    - "Among {cohort.get('participants', 0):,} participants in the MDA
      {STUDY_NAME} Study who reported an insurance type at enrollment
      (n = {overall.get('responders', 0):,}),
      {measures.get('medicaid', {}).get('pct_of_responders', 'n/a')}% reported
      Medicaid coverage."
    - "Among MOVR participants with a muscular dystrophy, spinal muscular
      atrophy or Pompe disease -- that is, excluding ALS -- {_group_pct(
      'Muscular dystrophies, SMA and Pompe disease')}% reported Medicaid
      coverage (n = {_group_n('Muscular dystrophies, SMA and Pompe disease')})."

    A figure cited without its population is not supported by this page.

    For figures beyond those published here, or for participant-level analyses,
    use the MOVR data request process linked in **Sign the DUA**.
            """
        )



_AMB_COLORS = {"Ambulatory": "#485cc7", "Not ambulatory": "#b7791f"}
_FIELD_LABELS = {
    "curramb": "Current ambulatory status",
    "whlchr": "Wheelchair use",
    "ttwr10m": "Timed 10 m walk/run",
    "walking": "ALSFRS-R walking",
    "amblloss": "Loss of ambulation",
    "walkuspt": "Never walked independently",
}


def _cnt(v) -> str:
    # A hidden cell is not necessarily below 11: the second, complementary cell is
    # hidden only so the first cannot be worked out. So say "suppressed", not "<11".
    return f"{v:,}" if isinstance(v, int) else "suppressed"


def _whole(v: float) -> int:
    """Round half up, so the chart and the table always show the same number."""
    import math
    return int(math.floor(v + 0.5))


def _pc(v) -> str:
    return f"{_whole(v)}%" if v is not None else "n/a"


def _src_n(b: dict, field: str):
    for x in b.get("status_sources", []):
        if x["field"] == field:
            return x.get("participants")
    return 0


def render_ambulatory():
    meta = ambulatory.get("metadata", {})
    diseases = ambulatory.get("diseases", [])

    st.header("Ambulatory Status")
    st.markdown(
        f"Whether participants could walk at their **most recent visit with an "
        f"ambulation assessment**, before the data cutoff "
        f"({meta.get('data_cutoff_date', 'n/a')}). This is the last recorded "
        f"status, not status today."
    )
    st.caption(
        "Current ambulatory status is used first for every disease. Where it is "
        "blank, other fields that answer the same question fill the gap. See "
        "**How it's derived**."
    )

    t_over, t_how, t_compare, t_recs, t_cite = st.tabs([
        "Overview", "How it's derived", "One field vs derived",
        "For analysts", "Cite and download",
    ])

    # ---- Overview: one chart, one compact table
    rows, chart_rows = [], []
    for b in diseases:
        s_ = {r["label"]: r for r in b["status_latest"]}
        a, n_ = s_["Ambulatory"], s_["Not ambulatory"]
        rows.append({
            "Disease": b["disease"],
            "Participants": f"{b['participants']:,}",
            "With a status": _pc(b['pct_assessed']),
            "Ambulatory": f"{_cnt(a['count'])} ({_pc(a['pct_of_assessed'])})",
            "Not ambulatory": f"{_cnt(n_['count'])} ({_pc(n_['pct_of_assessed'])})",
        })
        for lbl in ("Ambulatory", "Not ambulatory"):
            if s_[lbl].get("pct_of_assessed") is not None:
                chart_rows.append({
                    "Disease": b["disease"], "Status": lbl,
                    "Percent": s_[lbl]["pct_of_assessed"],
                    "Label": _pc(s_[lbl]["pct_of_assessed"]),
                    "Participants": s_[lbl]["count"],
                })

    with t_over:
        if chart_rows:
            cdf = pd.DataFrame(chart_rows)
            order = list(cdf["Disease"].unique())
            fig = px.bar(
                cdf, y="Disease", x="Percent", color="Status",
                orientation="h", barmode="stack",
                color_discrete_map=_AMB_COLORS,
                category_orders={"Status": ["Ambulatory", "Not ambulatory"],
                                 "Disease": order},
                hover_data={"Participants": ":,", "Percent": ":.1f"},
                text="Label",
            )
            fig.update_traces(textposition="inside",
                              insidetextfont_color="white",
                              marker_line_color="white", marker_line_width=2,
                              width=0.62)
            fig.update_layout(
                height=34 * len(order) + 90,
                xaxis=dict(range=[0, 100], title="", ticksuffix="%",
                           gridcolor="#e2e6ee"),
                yaxis=dict(title=""),
                legend=dict(orientation="h", y=1.12, x=0, title=""),
                plot_bgcolor="white", margin=dict(l=0, r=10, t=30, b=0),
                font=dict(size=12),
            )
            st.plotly_chart(fig, width="stretch")
        static_table(pd.DataFrame(rows))
        st.caption(
            "Percentages are of participants with a status. SMA figures include "
            "infants recorded as not yet walking."
        )
        with st.expander("Why some counts say \"suppressed\""):
            st.markdown(
                """
**Small counts are hidden to protect participants.** In a rare-disease registry a
group of a few people can be small enough to recognise someone, so any count
from 1 to 10 is shown as "suppressed". If hiding one number still let you work it
out by subtracting the others from the total, a second number is hidden too.
Diseases with a hidden count are left out of the chart, because a bar built from
an incomplete row would be misleading.

**The one exception is "no ambulation data".** That count is published even when
it is small. It describes the *record* (nobody filled in an ambulation field),
not the *person*, so it reveals nothing about anyone's health. Hiding it would
also force a second, real figure to be hidden alongside it. For FSHD that would
mean hiding how many participants cannot walk in order to protect the fact that
two records are incomplete, which protects no one and removes the figure people
came for.
                """
            )

    # ---- How it's derived
    with t_how:
        st.markdown(
            "At each visit the first field in the list that has a value is used. "
            "**Participants** is how many people's status came from each field. "
            "**Agreement** is how often a fill-in field gives the same answer as "
            "current ambulatory status."
        )
        h_rows = []
        for b in diseases:
            val = {v["field"]: v for v in b.get("validation", [])}
            for r in b["rules"]:
                v = val.get(r["field"])
                if r["field"] == "curramb":
                    agree = "reference"
                elif v and v.get("agreement_participant_pct") is not None:
                    agree = (f"{_pc(v['agreement_participant_pct'])} of "
                             f"{_cnt(v['paired_participants'])} people")
                else:
                    agree = "too few to measure"
                per_visit = (_pc(v["agreement_pct"]) if v and r["field"] != "curramb"
                             and v.get("agreement_pct") is not None else "")
                h_rows.append({
                    "Disease": b["disease"] if r["order"] == 1 else "",
                    "Step": r["order"],
                    "Field": f"{_FIELD_LABELS.get(r['field'], r['label'])} ({r['field']})",
                    "Participants": _cnt(_src_n(b, r["field"])),
                    "Agreement": agree,
                    "Per visit": per_visit,
                    "Confidence": "lower" if r["confidence"] == "lower" else "",
                })
        static_table(pd.DataFrame(h_rows))
        with st.expander("How agreement is measured, in plain terms"):
            st.markdown(
                """
A fill-in field is only trustworthy if it gives the same answer as the direct
question when both are available. So we look for the times a clinician filled in
**both** current ambulatory status and the fill-in field, and count how often the
two agree.

- **Agreement (per person).** Each participant counts once, at their most recent
  visit where both were filled in. "98% of 491 people" means that for 491 DMD
  participants we could compare wheelchair use with current ambulatory status,
  and they matched for 98% of them. This is the main figure.
- **Per visit.** Every visit where both were filled in counts separately. Someone
  seen ten times counts ten times, so frequent attenders weigh more. It is shown
  as a cross-check. When the two figures are close, the agreement does not hinge
  on a handful of heavily-followed participants.

**What agreement cannot tell you.** It is measured where current ambulatory
status *was* recorded, and the fill-in field is used where it *was not*. If the
visits with a blank status are different (for example earlier visits, or sites
that use a shorter form), the fill-in field could be less accurate there than the
figure suggests. That is why fields below about 90% are marked lower confidence,
and why every figure on this page says it is derived.
                """
            )
        with st.expander("Value rules for each field"):
            st.markdown(
                """
- **Current ambulatory status** (`curramb`). "Ambulatory with or without
  difficulty" = ambulatory. "Not ambulatory" = not. "Unknown" = no status.
- **Wheelchair use** (`whlchr`). "Never" and "Yes, intermittent (still able
  to walk)" = ambulatory. "Yes, permanent (not able to walk)" = not. "N/A,
  under age 3" = no status.
- **ALSFRS-R walking** (`walking`). Scores 2 to 4 = ambulatory, 0 and 1 = not.
- **Loss of ambulation** (`amblloss`, ALS). "Yes" = not ambulatory. Lower
  confidence: it agrees with current status only about 84% of the time, because
  many recorded as having lost ambulation still walk with difficulty.
- **Timed 10 m walk/run** (`ttwr10m`). A recorded time = walked at that visit.
- **Never walked independently** (`walkuspt` = No, SMA only). Lower-confidence
  last resort, used only from age 2, because a younger child may simply not walk
  yet. "Yes" is a milestone and is not used, because people who later lost the
  ability still carry it.
- **Same-day visits.** If two visits share the latest date, the higher field in
  the list wins, then "Not ambulatory".
- **Tested and rejected.** Mobility device lists (`mobdev`) agree only 29 to
  66% of the time. Owning a wheelchair does not mean a person cannot walk.
                """
            )

    # ---- Single field vs derived
    with t_compare:
        c_rows = [{
            "Disease": b["disease"],
            "Current ambulatory status alone": _pc(b['pct_assessed_curramb_only']),
            "Derived (all fields)": _pc(b['pct_assessed']),
        } for b in diseases]
        static_table(pd.DataFrame(c_rows))
        st.caption(
            "Share of each disease's participants with any ambulatory status at "
            "their last assessed visit."
        )

    # ---- For analysts
    with t_recs:
        for rec in ambulatory.get("recommendations", []):
            st.markdown(f"- {rec}")
        st.subheader("Known data quality issues")
        dq_rows = []
        for b in diseases:
            dq = b.get("data_quality") or {}
            if not dq:
                continue
            rv = dq.get("reversals")
            dq_rows.append({
                "Disease": b["disease"],
                "People with 2+ assessments": _cnt(dq.get("participants_with_2plus_assessments")),
                "Recorded as walking again after \"not ambulatory\"":
                    (f"{_cnt(rv)} ({_pc(dq['reversal_pct'])})"
                     if dq.get("reversal_pct") is not None else _cnt(rv)),
            })
        if dq_rows:
            static_table(pd.DataFrame(dq_rows))
        sma = next((b.get("data_quality") for b in diseases
                    if b["disease"] == "SMA"), None) or {}
        st.markdown(
            f"""
Some recorded values contradict each other or the diagnosis. We publish them as
recorded rather than correcting them, and flag them here so analyses can account
for them.

- **Walking again after "not ambulatory".** In DMD, BMD, LGMD, FSHD, ALS and
  Pompe, losing the ability to walk is progressive and not expected to reverse.
  A later "ambulatory" is most likely a data entry slip, or a different reading
  of the question (for example a few assisted steps counted as walking). It
  matters most for **time to loss of ambulation**, a common trial endpoint: a
  reversal can make the same person appear to lose ambulation twice, or not at
  all, depending on which visit is used.
- **SMA Type 0 or 1 recorded as walking.** By definition these children never
  sit or walk unaided, yet {_cnt(sma.get('sma_type01_ambulatory'))} of
  {_cnt(sma.get('sma_type01_assessed'))} with an assessment are recorded as
  ambulatory at their latest one.{" Some have an SMN-targeting therapy recorded (nusinersen, onasemnogene abeparvovec or risdiplam), and treated children do now reach milestones once thought impossible, so some of these may be real." if sma.get('sma_type01_ambulatory_some_on_smn_therapy') else ""}
  Others are more likely a misrecorded type or status. For SMA, a reversal is
  not automatically an error for the same reason.

**What to do.** For SMA, read status alongside type and treatment. For the
progressive diseases, define loss of ambulation as the first "not ambulatory"
that is not followed by "ambulatory" at a later visit, and report how many
participants that rule changed.
            """
        )
        st.markdown(
            "To see which fields carry data for a disease, use the **Data "
            "Dictionary**, which shows each field's form and the share of "
            "participants with data."
        )

    # ---- Cite and download
    with t_cite:
        accessed = date.today().strftime("%B %d, %Y").replace(" 0", " ")
        st.markdown(
            f"""
> OpenMOVR Initiative. *Community Snapshot: Ambulatory status, MDA
> {STUDY_NAME} Study.* OpenMOVR App {VERSION_LABEL}. Method version
> {meta.get('method_version', 'n/a')}, data cutoff
> {meta.get('data_cutoff_date', 'n/a')}. Accessed {accessed}.

Name the disease, the denominator (participants with a status) and that the
status is derived. For example, "Among DMD participants in the MDA
{STUDY_NAME} Study with an ambulation assessment, {_not_amb_pct('DMD')} were
not ambulatory at their last assessed visit (current ambulatory status,
supplemented by wheelchair use where blank)."
            """
        )
        d1, d2 = st.columns(2)
        d1.download_button(
            "Ambulatory status by disease (CSV)",
            pd.DataFrame(rows).to_csv(index=False),
            file_name="movr_ambulatory_status_by_disease.csv", mime="text/csv",
        )
        d2.download_button(
            "Full method and figures (JSON)",
            json.dumps(ambulatory, indent=2),
            file_name="movr_ambulatory_status.json", mime="application/json",
        )


def render_demographics():
    # --------------------------------------------------------------------------
    # Demographics
    # --------------------------------------------------------------------------

    st.header("Demographics")
    st.caption(
        "Collected at enrollment and identical in definition across all disease "
        "types."
    )


    def _dist_table(rows: list, label: str) -> pd.DataFrame:
        return pd.DataFrame([
            {
                label: r["label"],
                "Participants": f"{r['count']:,}",
                "%": f"{r.get('pct', '')}%" if r.get("pct") is not None else "",
            }
            for r in rows
        ])


    d1, d2 = st.columns(2)

    with d1:
        gender = demographics.get("gender", [])
        if gender:
            st.subheader("Sex")
            static_table(_dist_table(gender, "Sex"))

    with d2:
        race = demographics.get("race_ethnicity", [])
        if race:
            st.subheader("Race and ethnicity")
            static_table(_dist_table(race, "Race / ethnicity"))
            st.caption(
                "Participants selecting more than one category are reported as "
                "Multiracial."
            )

    age_hist = demographics.get("age_at_enrollment", [])
    age_summary = demographics.get("age_at_enrollment_summary", {})

    if age_hist:
        st.subheader("Age at enrollment")
        fig = px.bar(
            pd.DataFrame({
                "Age band": [b["label"] for b in age_hist],
                "Participants": [b["count"] for b in age_hist],
            }),
            x="Age band",
            y="Participants",
            text="Participants",
            color="Participants",
            color_continuous_scale=_SEQ,
        )
        fig.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig.update_layout(height=380, showlegend=False, coloraxis_showscale=False,
                          xaxis_title="", yaxis_title="Participants")
        st.plotly_chart(fig, width="stretch")
        if age_summary.get("median") is not None:
            st.caption(
                f"n = {age_summary.get('n', 0):,}. "
                f"Median {age_summary['median']} years, "
                f"mean {age_summary.get('mean')} years, "
                f"range {age_summary.get('min')}-{age_summary.get('max')} years. "
                "The distribution is bimodal: the pediatric-onset conditions "
                "enroll children, while ALS and FSHD enroll adults."
            )

    e1, e2 = st.columns(2)

    with e1:
        employment = demographics.get("employment_status", [])
        if employment:
            st.subheader("Employment status")
            static_table(_dist_table(employment, "Employment status"))
            st.caption(
                "Recorded at enrollment. Not collected for all participants, and "
                "not applicable to participants enrolled as children."
            )

    with e2:
        education = demographics.get("education_level", [])
        if education:
            st.subheader("Education level")
            static_table(_dist_table(education, "Highest level completed"))
            st.caption(
                "Recorded at enrollment. \"Never attended / Kindergarten only\" "
                "largely reflects participants enrolled as young children."
            )



def render_diagnosis():
    # --------------------------------------------------------------------------
    # Minimum diagnosis
    # --------------------------------------------------------------------------

    st.header("Diagnosis")
    if diagnosis.get("note"):
        st.caption(diagnosis["note"])

    age_dx = diagnosis.get("age_at_diagnosis", [])
    gen_cf = diagnosis.get("genetic_confirmation", [])

    if age_dx:
        st.subheader("Age at diagnosis")
        dx_df = pd.DataFrame([
            {
                "Disease": r["disease"],
                "n": f"{r['n']:,}",
                "Median (years)": r["median"],
                "Mean (years)": r["mean"],
                "Range (years)": f"{r['min']}-{r['max']}",
            }
            for r in age_dx
        ])
        static_table(dx_df)
        fig = px.bar(
            pd.DataFrame({
                "Disease": [r["disease"] for r in age_dx],
                "Median age at diagnosis": [r["median"] for r in age_dx],
            }),
            x="Disease",
            y="Median age at diagnosis",
            text="Median age at diagnosis",
            color="Median age at diagnosis",
            color_continuous_scale=_SEQ,
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(height=400, coloraxis_showscale=False, xaxis_title="",
                          yaxis_title="Median age at diagnosis (years)")
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Pompe is not shown: age at diagnosis is not captured in a directly "
            "comparable field. Values are restricted to 0-110 years to exclude "
            "data-entry errors."
        )

    if gen_cf:
        st.subheader("Genetic confirmation of diagnosis")
        cf_df = pd.DataFrame([
            {
                "Disease": r["disease"],
                "Answered": f"{r['answered']:,}",
                "Genetically confirmed": f"{r['confirmed']:,}",
                "% confirmed": f"{r['pct']}%",
            }
            for r in gen_cf
        ])
        static_table(cf_df)
        st.caption(
            "Confirmation by laboratory testing or via a tested family member. "
            "Participants answering \"Unknown\" are excluded from the denominator. "
            "ALS and FSHD are not shown: they record genetic findings through "
            "different fields (gene mutation and 4q35 deletion respectively) that "
            "are not comparable to a single confirmation flag."
        )



# --------------------------------------------------------------------------
# Topic switch. One topic at a time keeps the page short. The choice lives in
# the URL (?topic=ambulatory) so a figure can be linked to directly.
# --------------------------------------------------------------------------

topic = _qp_topic

st.markdown("")
def render_overview():
    st.header("Enrollment and follow-up")
    _dis = [dict(d, disease={"POM": "Pompe"}.get(d.get("disease"), d.get("disease")))
            for d in _full.get("disease_distribution", {}).get("diseases", [])]
    if _dis:
        st.subheader("Participants by disease")
        c1, _sp = st.columns([1, 1])
        with c1:
            display_disease_table(_dis, show_columns=["disease", "patient_count", "percentage"])
    render_followup(_full)


{
    "overview": render_overview,
    "clinical": lambda: render_clinical_data(_full),
    "insurance": render_insurance,
    "ambulatory": render_ambulatory,
    "demographics": render_demographics,
    "diagnosis": render_diagnosis,
}[topic]()

# --------------------------------------------------------------------------
# Full download
# --------------------------------------------------------------------------

st.markdown("")
st.subheader("Download")
st.caption(
    "Aggregated statistics only. No individual-level data is included."
)

st.download_button(
    "Download this community snapshot (JSON)",
    json.dumps(profile, indent=2),
    file_name="movr_community_snapshot.json",
    mime="application/json",
)

render_page_footer()
