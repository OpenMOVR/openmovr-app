"""
Home: the front door of the OpenMOVR App.

Says what the data is, gives the four headline numbers, and routes the reader to the
page that answers their question. Figures meant to be cited live on the Community
Snapshot, not here, so the two pages no longer overlap (v0.6.0).
"""

import streamlit as st

from api import StatsAPI
from components.charts import create_disease_distribution_chart, create_site_map
from components.sidebar import (
    inject_global_css, render_page_footer, render_page_header, render_sidebar_footer,
)
from config.settings import (
    APP_VERSION, STUDY_FULL_NAME, STUDY_PROTOCOL, STUDY_START, STUDY_END,
    DATA_RELEASE, DATA_RELEASE_NAME, DATA_RELEASE_ISSUED, DATA_CITATION, USNDR_CAVEAT,
)
from utils.cache import get_cached_snapshot

inject_global_css()
render_sidebar_footer()
render_page_header("OpenMOVR App", f"Aggregate figures from {STUDY_FULL_NAME}")

if not StatsAPI.snapshot_exists():
    st.error("Statistics snapshot not found. Run `python scripts/generate_stats_snapshot.py`.")
    st.stop()

snapshot = get_cached_snapshot()
enrollment = snapshot.get("enrollment", {})
facilities = snapshot.get("facilities", {})
diseases = [dict(d, disease={"POM": "Pompe"}.get(d.get("disease"), d.get("disease")))
            for d in snapshot.get("disease_distribution", {}).get("diseases", [])]
longitudinal = snapshot.get("longitudinal", {})
cohort_stats = enrollment.get("movr_stats") or {}

n_participants = enrollment.get("total_patients", 0)
n_sites = facilities.get("total_facilities", 0)

st.markdown(
    f"""
    The **MOVR Data Hub** is MDA's clinical registry of people living with neuromuscular
    disease, collected at participating care centers under the {STUDY_PROTOCOL} protocol
    from {STUDY_START} to {STUDY_END}. This app publishes aggregate figures from
    **{DATA_RELEASE_NAME}**, the same release researchers receive. Nothing here
    identifies a participant, and no count from 1 to 10 is shown.
    """
)

# --------------------------------------------------------------------------
# Headline numbers
# --------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Participants", f"{n_participants:,}",
          help=f"At least one MOVR Data Hub visit from {STUDY_START}. A participant "
               "with more than one enrollment is counted once.")
c2.metric("Clinical sites", f"{n_sites:,}")
c3.metric("Disease types", f"{len(diseases)}")
c4.metric("Clinic visits", f"{longitudinal.get('total_encounters', 0):,}",
          help="Visits for these participants, including linked USNDR visits and "
               "earlier visits sites entered under the MOVR Data Hub protocol.")
st.caption(f"Cite a figure with its population and the data release (Release {DATA_RELEASE}). "
           "Each page states both.")

# --------------------------------------------------------------------------
# This release
# --------------------------------------------------------------------------
st.subheader(f"This release, {DATA_RELEASE_NAME}")
st.markdown(
    f"""
    Issued {DATA_RELEASE_ISSUED}, with data to {STUDY_END}. Participants also followed
    under USNDR, MDA's first study, carry their linked USNDR visits, so each
    participant's history is in one place. {USNDR_CAVEAT}

    App version {APP_VERSION.rsplit('.', 1)[0]}.x always carries Release {DATA_RELEASE}.
    When the data changes, the release and the app move together.
    """
)
only = cohort_stats.get("movr_data_hub_only")
linked = cohort_stats.get("carried_over_from_usndr")
review = cohort_stats.get("study_under_review")
if only is not None and linked is not None and review is not None:
    st.markdown(
        f"""
| Participants | Count |
|---|---:|
| MOVR Data Hub only | {only:,} |
| With linked USNDR history | {linked:,} |
| Study under review | {review:,} |
| **All participants** | **{n_participants:,}** |
"""
    )
    st.caption(
        "Study under review means the data carries a USNDR flag but no USNDR visits. "
        "MDA is checking which study these participants belong to. They are in the total "
        "and left out of MOVR Data Hub only until that is settled."
    )
st.markdown(
    "Researchers can request the participant-level data, with its Data Guide, "
    "through the [MOVR Data Hub request form](https://mdausa.tfaforms.net/389761). "
    "Cite the data as"
)
st.code(DATA_CITATION, language=None)

# --------------------------------------------------------------------------
# How to use this app
# --------------------------------------------------------------------------
st.subheader("How to use this app")
st.markdown("Start from the question you have. The first five pages are public. "
            "The last is for researchers who need participant-level analytics.")

ROUTES = [
    ("pages/0_Community_Snapshot.py", "Community Snapshot", ":material/insights:",
     "Figures to cite. Enrollment and follow-up, health insurance, ambulatory status, "
     "demographics, diagnosis and the clinical data collected, each with its method."),
    ("pages/1_Disease_Explorer.py", "Disease Explorer", ":material/biotech:",
     "One disease at a time. Its participants, demographics and diagnosis profile."),
    ("pages/2_Facility_View.py", "Facility View", ":material/map:",
     "The participating sites on a map, filterable by disease."),
    ("pages/3_Data_Dictionary.py", "Data Dictionary", ":material/menu_book:",
     "Every field collected, by clinical domain, with how many participants have data."),
    ("pages/4_About.py", "About", ":material/info:",
     "The study and its history, how earlier data was entered, and the version history."),
    ("pages/5_Sign_the_DUA.py", "Sign the DUA", ":material/lock_open:",
     "Researchers. A data use agreement opens the clinical analytics for DMD, LGMD, "
     "ALS and SMA, site analytics and downloads."),
]
for row in range(0, len(ROUTES), 3):
    cols = st.columns(3)
    for col, (path, label, icon, text) in zip(cols, ROUTES[row:row + 3]):
        with col.container(border=True, height="stretch"):
            st.page_link(path, label=f"**{label}**", icon=icon)
            st.caption(text)

# --------------------------------------------------------------------------
# Participants by disease
# --------------------------------------------------------------------------
st.subheader("Participants by disease")
if diseases:
    st.plotly_chart(
        create_disease_distribution_chart(diseases, chart_type="horizontal_bar"),
        width="stretch", key="home_disease_chart",
    )
    st.caption("Enrollment and follow-up by disease are on the Community Snapshot.")

# --------------------------------------------------------------------------
# Participating sites
# --------------------------------------------------------------------------
st.subheader("Participating sites")
site_locations = facilities.get("site_locations", [])
if site_locations:
    site_map = create_site_map(site_locations, title="")
    if site_map:
        st.plotly_chart(site_map, width="stretch", key="home_site_map")
    mapped = [s for s in site_locations
              if s.get("continental", True) and s.get("lat") is not None]
    mapped_states = {s["state"] for s in mapped if s.get("state")}
    where = f"{len(mapped_states - {'DC'})} states" + (" and DC" if "DC" in mapped_states else "")
    extra = []
    n_pr = sum(1 for s in site_locations if s.get("state") == "PR")
    if n_pr:
        extra.append(f"{n_pr} site in Puerto Rico" if n_pr == 1 else f"{n_pr} sites in Puerto Rico")
    n_noloc = sum(1 for s in site_locations
                  if s.get("lat") is None and s.get("state") != "PR")
    if n_noloc:
        extra.append(f"{n_noloc} site{'s' if n_noloc != 1 else ''} without a recorded location")
    st.caption(
        f"{len(site_locations)} sites. {len(mapped)} are on the map, across {where}. "
        + (f"Not on the map, {' and '.join(extra)}. " if extra else "")
        + "Filter by disease on the Facility View page."
    )
else:
    st.info("Site locations are not available.")

render_page_footer()
