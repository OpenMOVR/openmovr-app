"""
Data Release 1.0: what the release is, how 3,710 is counted, and what USNDR linking adds.

Figures come from stats/data_release.json, copied from the Release 1.0 companion tables.
The point this page has to make is that linking USNDR adds visits, never participants.
"""

import json
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from components.sidebar import (
    inject_global_css, render_page_footer, render_page_header, render_sidebar_footer,
)
from components.theme import CATEGORICAL
from config.settings import (
    DATA_CITATION, DATA_RELEASE, DATA_RELEASE_ISSUED, DATA_RELEASE_TITLE, STUDY_END,
    USNDR_CAVEAT,
)

inject_global_css()
render_sidebar_footer()
render_page_header(
    f"Data Release {DATA_RELEASE}",
    f"{DATA_RELEASE_TITLE}, issued {DATA_RELEASE_ISSUED}, with data to {STUDY_END}",
)

_path = Path(__file__).parent.parent / "stats" / "data_release.json"
if not _path.exists():
    st.error("Release figures not found (stats/data_release.json).")
    st.stop()
rel = json.loads(_path.read_text())
enr, part, vis, old = rel["enrollments"], rel["participants"], rel["visits"], rel["earlier_count"]
groups = part["groups"]
g = {x["key"]: x for x in groups}

st.markdown(
    f"""
    This is the dataset researchers receive, and every figure in this app comes from it.

    - Every participant has at least one MOVR Data Hub visit from January 1, 2019 on
    - Some participants were also followed under USNDR, MDA's first study (2013 to 2018).
      MDA linked their earlier USNDR visits, so each participant's history is in one place
    - **Linking adds visits, never participants.** A participant with more than one
      enrollment is counted once
    - {USNDR_CAVEAT}
    """
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Participants", f"{part['total']:,}")
c2.metric("MOVR Data Hub visits", f"{vis['movr_data_hub']:,}",
          help=f"{vis['movr_from_2019']:,} from 2019 on, and {vis['movr_retrospective']:,} "
               "earlier visits sites entered under the MOVR Data Hub protocol.")
c3.metric("Linked USNDR visits", f"{vis['usndr']:,}")
c4.metric("All visits", f"{vis['total']:,}")

# --------------------------------------------------------------------------
# How 3,710 is counted
# --------------------------------------------------------------------------
st.subheader(f"How {part['total']:,} is counted")
st.markdown(
    f"""
A participant can have more than one enrollment, most often because they moved to a new
site and were enrolled again there. MDA links enrollments that belong to the same
participant and counts the participant once.

| | Count |
|---|---:|
| Enrollments with a MOVR Data Hub visit from 2019 on | {enr['with_visit_from_2019']:,} |
| Enrollments that belong to a participant already counted (enrolled again, often at a new site) | {enr['second_enrollments_same_participant']:,} |
| **Unique participants** | **{part['total']:,}** |

The release also holds {enr['usndr_only_enrollments_linked']:,} USNDR-only enrollments. Each
belongs to one of {enr['usndr_only_enrollments_participants']:,} participants already
counted, so they add those participants' earlier USNDR visits and no participants.
"""
)

COLORS = {"movr_only": CATEGORICAL[0], "usndr_same": CATEGORICAL[1],
          "usndr_linked": CATEGORICAL[2], "under_review": CATEGORICAL[3]}

fig = go.Figure()
for x in groups:
    fig.add_bar(
        y=["Participants"], x=[x["participants"]], name=x["label"], orientation="h",
        marker=dict(color=COLORS[x["key"]], line=dict(color="white", width=2)),
        text=[f"{x['participants']:,}"], textposition="inside", insidetextanchor="middle",
        hovertemplate=f"{x['label']}<br>%{{x:,}} participants<extra></extra>",
    )
fig.update_layout(
    barmode="stack", height=190, margin=dict(l=10, r=10, t=10, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.05, x=0, traceorder="normal"),
    xaxis=dict(title=None, showgrid=False, tickformat=","), yaxis=dict(visible=False),
    uniformtext=dict(minsize=10, mode="hide"),
)
st.markdown(f"**Figure 1. {part['total']:,} participants, by USNDR history**")
st.plotly_chart(fig, width="stretch", key="release_participants")
st.caption(
    f"Every one of the {part['total']:,} has MOVR Data Hub visits from 2019 on. Study "
    "under review means the data carries a USNDR flag but no USNDR visits. MDA is "
    "checking which study these participants belong to."
)

# --------------------------------------------------------------------------
# What linking adds
# --------------------------------------------------------------------------
st.subheader("What USNDR linking adds")
fig2 = go.Figure()
order = list(reversed(groups))
for name, key, color in (("MOVR Data Hub visits", "movr_visits", CATEGORICAL[0]),
                         ("Linked USNDR visits", "usndr_visits", CATEGORICAL[1])):
    fig2.add_bar(
        y=[x["label"] for x in order], x=[x[key] for x in order], name=name, orientation="h",
        marker=dict(color=color, line=dict(color="white", width=2)),
        text=[f"{x[key]:,}" if x[key] else "" for x in order], textposition="auto",
        hovertemplate=f"%{{y}}<br>{name}, %{{x:,}}<extra></extra>",
    )
fig2.update_layout(
    barmode="stack", height=300, margin=dict(l=10, r=10, t=10, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, traceorder="normal"),
    xaxis=dict(title="Visits", tickformat=","), yaxis=dict(title=None),
)
st.markdown("**Figure 2. Visits by participant group and source**")
st.plotly_chart(fig2, width="stretch", key="release_visits")
st.caption(
    f"USNDR visits belong only to the {g['usndr_same']['participants'] + g['usndr_linked']['participants']:,} "
    "participants also followed under USNDR. The participant count is the same with or "
    "without them. MOVR Data Hub visits include earlier visits sites entered under the "
    "MOVR Data Hub protocol, combined here so no small count is shown."
)

# --------------------------------------------------------------------------
# If you only want MOVR Data Hub data
# --------------------------------------------------------------------------
st.subheader("If you only want MOVR Data Hub data")
st.markdown(
    f"""
| What you want | Participants | Visits |
|---|---:|---:|
| All participants, without the USNDR visits | {part['total']:,} | {vis['movr_data_hub']:,} |
| Only participants never followed under USNDR | {g['movr_only']['participants']:,} | {g['movr_only']['movr_visits']:,} |
| Everything in the release | {part['total']:,} | {vis['total']:,} |

The first row is usually what "MOVR Data Hub only" means. Both filters are one column in
the companion tables that come with the data.
"""
)

# --------------------------------------------------------------------------
# Earlier counts
# --------------------------------------------------------------------------
st.subheader("Why earlier versions showed 3,444")
st.markdown(
    f"""
Before Release {DATA_RELEASE}, this app counted {old['enrollments']:,} enrollments,
{old['participants']:,} participants. That count left out anyone whose enrollment carried
a USNDR flag, even when they had MOVR Data Hub visits from 2019 on. Release {DATA_RELEASE}
counts them, because they were enrolled and seen under the MOVR Data Hub protocol. None of
them is a second count of someone already included.

| | Participants |
|---|---:|
| Earlier count | {old['participants']:,} |
| Started in USNDR and continued in the MOVR Data Hub on the same enrollment | {old['added_usndr_same_enrollment']:,} |
| Study under review | {old['added_under_review']:,} |
| **Release {DATA_RELEASE}** | **{part['total']:,}** |
"""
)

# --------------------------------------------------------------------------
# Get and cite the data
# --------------------------------------------------------------------------
st.subheader("Get and cite the data")
st.markdown(
    "Researchers can request the participant-level data through the "
    "[MOVR Data Hub request form](https://mdausa.tfaforms.net/389761). The data comes with "
    "companion tables and a Data Guide that explains every count on this page. "
    "Cite the data as"
)
st.code(DATA_CITATION, language=None)
st.caption(
    f"App version 1.0.x always carries Release {DATA_RELEASE}. If MDA corrects the data, "
    "the release becomes 1.1 and the app moves with it."
)

render_page_footer()
