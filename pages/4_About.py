"""
About Page

Project information, study details, access tiers, and version history.
"""

import sys
from pathlib import Path

app_dir = Path(__file__).parent.parent
sys.path.insert(0, str(app_dir))

import streamlit as st
from config.settings import (
    PAGE_ICON, APP_VERSION, STUDY_NAME, STUDY_PROTOCOL, STUDY_AKA,
    STUDY_START, STUDY_END, STUDY_STATUS, STUDY_FULL_NAME,
    HISTORY_SOURCE_URL, USNDR_DEFINITION, USNDR_CAVEAT, RETROSPECTIVE_NOTE,
    DATA_RELEASE, DATA_RELEASE_NAME, DATA_CITATION, VERSION_PAIRS,
)
from config.contact import (
    ADMIN_EMAIL, FEEDBACK_FORM_URL, FEEDBACK_FORM_ENABLED,
    GITHUB_ISSUES_URL
)
from components.sidebar import inject_global_css, render_sidebar_footer, render_page_footer

_logo_path = Path(__file__).parent.parent / "assets" / "openmovr-mark-512.png"

st.set_page_config(
    page_title="About - OpenMOVR App",
    page_icon=str(_logo_path) if _logo_path.exists() else PAGE_ICON,
    layout="wide",
)

inject_global_css()
render_sidebar_footer()

try:
    from utils.cache import get_cached_snapshot
    _N_SITES = get_cached_snapshot()["facilities"]["total_facilities"]
except Exception:
    _N_SITES = "the"

# ---- Page content ----
st.title("About OpenMOVR App")

st.markdown(
    f"""
    OpenMOVR App is an open-source analytics dashboard for
    {STUDY_FULL_NAME} (the {STUDY_NAME}, also known as {STUDY_AKA}), MDA's
    second study, a clinical registry run under the {STUDY_PROTOCOL} protocol
    from {STUDY_START} to {STUDY_END}
    ({STUDY_STATUS.lower()}).

    The registry captures longitudinal clinical data for seven rare
    neuromuscular diseases (ALS, DMD, BMD, SMA, LGMD, FSHD, and Pompe
    disease) across {_N_SITES} participating sites in the United States and
    Puerto Rico.

    The app is built for the research community: clinical researchers,
    academic institutions, and participant advocacy groups working to
    advance disease understanding and drug development.  It uses modern
    data visualization and cohort-browsing tools to make registry insights
    accessible and actionable, with capabilities that will grow over time.

    All data access is governed by the MOVR Data Hub governance policy
    and supports the registry's mission of driving progress in
    neuromuscular disease research.
    """
)

# ---- Impact & Vision ----
st.markdown("---")
st.subheader("Why OpenMOVR")

st.markdown(
    """
    We want participants to land here and see what their enrollment is
    contributing to.  We want researchers and clinicians to see what
    questions this data can answer.  That is the idea behind OpenMOVR.

    The longer-term vision includes cohort-building tools, longitudinal
    trend analysis, and purpose-built applications aligned with the
    registry's mission.  More is being built.
    """
)

# ---- Study Details ----
st.markdown("---")
st.subheader("Study Details")

st.markdown(
    f"""
    | | |
    |---|---|
    | **Study** | {STUDY_FULL_NAME}, also called the {STUDY_NAME}, and also known as {STUDY_AKA}. MDA's second study |
    | **Protocol** | {STUDY_PROTOCOL} protocol |
    | **Study Period** | {STUDY_START} to {STUDY_END}. Earlier USNDR visits are included for participants linked to the MOVR Data Hub, see below |
    | **Data release** | {DATA_RELEASE_NAME}, issued December 2026 |
    | **Predecessor** | USNDR, the United States Neuromuscular Disease Registry, MDA's first study (2013 to 2018), with its own protocol |
    | **Status** | {STUDY_STATUS} |
    | **Diseases** | ALS, DMD, BMD, SMA, LGMD, FSHD, Pompe |
    | **Data Sponsor** | Muscular Dystrophy Association (MDA) |
    | **Sites** | {_N_SITES}, across the United States and Puerto Rico |

    *The MDA sponsors the MOVR study and data collection.  The OpenMOVR App
    is an independent open-source project created by Andre Paredes and Jessica Waits.*
    """
)

st.markdown("#### Data from before 2019")
st.markdown(RETROSPECTIVE_NOTE)

st.markdown("#### USNDR history")
st.markdown(
    f"{USNDR_DEFINITION}\n\n{USNDR_CAVEAT}\n\n"
    f"Source: OpenMOVR, *Where MOVR is going*, [{HISTORY_SOURCE_URL}]({HISTORY_SOURCE_URL})."
)

# ---- Access Tiers ----
st.markdown("---")
st.subheader("Access Tiers")

col_pub, col_prov = st.columns(2)

with col_pub:
    st.markdown(
        """
        <div style='background: #E8F5E9; border-left: 4px solid #4CAF50;
        padding: 16px; border-radius: 0 4px 4px 0; min-height: 380px;'>
        <h4 style='margin-top:0;'>Public Access</h4>
        <p style='font-size:0.95em;'>
        Available to everyone, no login required.
        </p>
        <ul style='font-size:0.9em;'>
            <li>Aggregated enrollment &amp; disease distribution</li>
            <li>Anonymized site map</li>
            <li>Disease Explorer with demographic breakdowns</li>
            <li>Clinical Summary Preview per disease (prototype)</li>
            <li>Curated Data Dictionary (1,024 clinical fields)</li>
            <li>Clinical data highlights (functional scores, medications,
                trials, hospitalizations)</li>
        </ul>
        <p style='font-size:0.85em; color:#666;'>
        All data shown is pre-computed aggregated statistics (snapshots).
        No individual-level data is connected or displayed.
        For downloadable data, see Provisioned Access.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_prov:
    st.markdown(
        """
        <div style='background: #f6f7fa; border-left: 3px solid #485cc7;
        padding: 16px; border-radius: 0 4px 4px 0; min-height: 380px;'>
        <h4 style='margin-top:0;'>Provisioned Access</h4>
        <p style='font-size:0.95em;'>
        Requires a signed Data Use Agreement (DUA).
        </p>
        <ul style='font-size:0.9em;'>
            <li><strong>Site Analytics</strong>, site-level reports with
                facility names, site-vs-overall comparisons, per-disease
                breakdowns</li>
            <li><strong>Download Center</strong>, export tables as CSV,
                download snapshot data for custom analytics</li>
            <li><strong>Clinical Analytics</strong>, disease-specific
                analytics (DMD, LGMD, ALS, SMA) with motor scores,
                therapeutics, genetics, longitudinal trends, and data tables</li>
            <li><em>Coming soon:</em> Cohort Builder, custom longitudinal
                analytics</li>
        </ul>
        <p style='font-size:0.85em; color:#666;'>
        Available to <strong>participating sites</strong>, <strong>PAGs</strong>,
        <strong>researchers</strong>, and <strong>participants</strong> under the
        MOVR Data Hub governance policy.<br><br>
        All other inquiries, including those from organizations seeking
        data access, should be directed to the MOVR team to discuss
        alignment with the registry's mission and objectives.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("")

st.markdown(
    """
    <div style='text-align: center; margin: 1rem 0;'>
    <a href="https://mdausa.tfaforms.net/389761" target="_blank"
       style='background: #485cc7; color: white; padding: 10px 24px;
       border-radius: 4px; text-decoration: none; font-weight: bold;'>
       Sign the DUA
    </a>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---- Roadmap ----
st.markdown("---")
st.subheader("Roadmap")

st.markdown(
    """
    | Feature | Status |
    |---------|--------|
    | Community Snapshot (study-wide demographics, insurance, diagnosis) | Prototype |
    | Public dashboard with aggregated statistics | Prototype |
    | Anonymized site map with per-disease filters | Prototype |
    | Disease Explorer with cascading filters | Prototype |
    | Curated Data Dictionary (1,024 fields, 19 clinical domains) | Prototype |
    | DMD Clinical Analytics (genetics, therapeutics, functional outcomes) | Prototype |
    | LGMD Clinical Analytics (subtypes, diagnostic journey, medications) | Prototype |
    | ALS Clinical Analytics (ALSFRS-R, milestones, respiratory) | Prototype |
    | SMA Clinical Analytics (motor scores, SMN2 genetics, therapeutics) | Prototype |
    | Disease-specific therapies tracking | Prototype |
    | Site Analytics (DUA required) | Prototype |
    | Download Center (DUA required) | Prototype |
    | Additional clinical analytics (BMD, FSHD, Pompe) | Planned |
    | Cohort Builder with custom filters | Planned |
    | Longitudinal trend analysis | Planned |
    | Participant-facing data summaries | Planned |
    """
)

# ---- Version ----
st.markdown("---")
st.subheader("Versions and data releases")

st.markdown(
    f"""
    Every app version carries one numbered data release, and its major and minor
    numbers match that release. App 1.0.x carries Release 1.0. A fix to the app
    alone changes the last number and no figure. When MDA corrects or adds data,
    the release becomes 1.1 and the app becomes 1.1.0, so a figure read here always
    matches the data researchers receive. The app is in active development, and
    its figures come from Release {DATA_RELEASE}. Cite the data as

    > {DATA_CITATION}
    """
)
st.markdown(
    "| App version | Data release | What it counts |\n|---|---|---|\n"
    + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in VERSION_PAIRS)
)

st.subheader("Version history")

st.caption(
    "Figures cited from this app should name the version they were read "
    "from. Each release below states what changed."
)

st.markdown(
    f"""
    **v{APP_VERSION}**, released 2026-12-22 (current), Data Release 1.0
    - No figure changed
    - A Preview banner, and a link back to the OpenMOVR website on every page
    - Wording cleanup across pages
    - A notebook, `notebooks/app_figures.ipynb`, that redraws every chart as HTML and PNG

    **v1.0.0**, released 2026-12-18, Data Release 1.0
    - **Paired with a numbered data release.** Every figure comes from
      MOVR Data Hub with USNDR Linked, Release 1.0, the release researchers
      receive. App 1.0.x always carries Release 1.0
    - **3,710 participants at 59 sites.** The app now counts participants, not
      enrollments. A participant with more than one enrollment is counted once.
      The earlier figure, 3,743, counted enrollments
    - 13,006 clinic visits, with linked USNDR visits added and copied forms left out
    - **Data Release 1.0 page.** How 3,710 is counted, and two figures showing that
      USNDR linking adds visits, not participants
    - USNDR data is included only for participants linked to the MOVR Data Hub

    **v0.6.2**, released 2026-12-02
    - Facility View: the note on withheld site counts sits under the total

    **v0.6.1**, released 2026-12-02
    - **Facility View** shows the full total (3,743 enrollments) and explains
      at the top why some sites show no count. Average, median and site ranges
      now account for those sites
    - Pages that need a data use agreement no longer error when run locally
      without a secrets file

    **v0.6.0**, released 2026-12-02
    - **New design.** Home is the front door, with a guide to every page.
      Every figure to cite is on the Community Snapshot. The sidebar groups
      public pages and pages that need a data use agreement
    - **OpenMOVR look**, matching openmovr.github.io: the OpenMOVR mark,
      colors and type, and charts that keep one color per disease
    - Disease is taken from the diagnosis form in every table
    - Study naming: MOVR Data Hub protocol, also known as MDA MOVR 1.0

    **v0.5.0**, released 2026-12-02
    - **3,743 at 59 sites.** Everyone with data from January 1, 2019 on is
      counted, including 281 first followed under USNDR who continued in the
      MOVR Data Hub. All figures are recalculated. 3,743 was shown as
      participants but counted enrollments. Release 1.0 replaced it with
      3,710 participants
    - Withheld small counts show as suppressed, never as 0

    **v0.4.0**, released 2026-12-02
    - **Small counts protected everywhere.** No published figure shows 1 to 10
      participants. Small categories are combined, neighboring age bands
      merged, and small site counts hidden in groups
    - **Ambulatory status** on the Community Snapshot: status at each
      participant's last assessed visit, using current ambulatory status first
      and other fields where it is blank, with how each is derived, how well
      it agrees, and known data quality issues
    - **Data Dictionary** shows, for each field and disease, whether it is on
      the form and how many participants have data
    - **Enrollment over time** by disease and quarter; state-level enrollment
      is no longer published
    - **58 sites**: two sites were counted twice under a second facility ID
    - **Study dates and definitions**: MOVR Data Hub Study from January 1,
      2019; USNDR defined and cited; how retrospective data was entered

    **v0.3.0**, released 2026-09-28
    - **Community Snapshot** page: study-wide demographics, health insurance
      and minimum diagnosis elements across all seven disease types
    - Health insurance reported four ways (overall, by disease, by disease
      group, and by age band at enrollment) with denominators, multi-select
      handling and small-cell suppression stated on the page
    - Methods tab and suggested citation added for external reference
    - Data provenance banner replaces the prototype banner: states the data
      extract date, the statistics generation date and the app version
    - Snapshot generator preserves site coordinates when the optional
      geocoder is unavailable

    **v0.2.0**, released 2026-02-10
    - Public dashboard with aggregated enrollment, disease distribution, and longitudinal metrics
    - Disease Explorer with demographic breakdowns, diagnosis profiles, and Clinical Summary Preview
    - Clinical Analytics for DMD, LGMD, ALS, and SMA organized by clinical domains (DUA required)
    - Curated Data Dictionary with 1,024 fields classified into 19 clinical domains
    - Anonymized site map with per-disease filtering across 60+ participating sites
    - Disease-specific therapies tracking (gene therapy, antisense, ERT, disease-modifying)
    - Cumulative and monthly enrollment charts per disease and across registry
    - Site Analytics with site-vs-overall comparisons (DUA required)
    - Download Center for data exports (DUA required)
    - Facility View with top-site rankings and geographic distribution
    """
)

# ---- Get Help / Contact ----
st.markdown("---")
st.subheader("Get Help or Provide Feedback")

col_users, col_devs = st.columns(2)

with col_users:
    st.markdown("### For Users")
    st.markdown(
        f"""
        **Clinicians • Researchers • Data Managers**
        
        - **Report issues or suggest features**:  
          [Click here to submit feedback]({FEEDBACK_FORM_URL})
          
        - **Data access or study questions**:  
          [{ADMIN_EMAIL}](mailto:{ADMIN_EMAIL})
          
        - **Study participants in MOVR**:  
          [Visit the Pilot Page](https://openmovr.github.io/pilot/)
        
        <div style='background: #FFF3E0; padding: 12px; border-radius: 4px; 
                    margin-top: 12px; border-left: 3px solid #FF9800;'>
        <strong>Privacy Note:</strong> Do not include patient names, medical 
        record numbers, or other PHI in feedback submissions.
        </div>
        """,
        unsafe_allow_html=True
    )

with col_devs:
    st.markdown("### For Developers & Initiative")
    st.markdown(
        f"""
        **Open Source Contributors & OpenMOVR Initiative**
        
        - **OpenMOVR Initiative inquiries**:  
          [andre.paredes@ymail.com](mailto:andre.paredes@ymail.com)
        
        - **Report technical issues**:  
          [GitHub Issues]({GITHUB_ISSUES_URL})
          
        - **Submit code contributions**:  
          [GitHub Repository](https://github.com/OpenMOVR/openmovr-app)
          
        - **View documentation**:  
          See `docs/` folder in repository
        
        Contributions welcome! See CONTRIBUTING.md for guidelines.
        """
    )

st.info(
    "**Tip**: Use the **'Report Issue or Feedback'** button at the top of each page or in the sidebar "
    "for quick access to the feedback form."
)

# ---- Footer ----
render_page_footer()
