"""
Webapp Configuration

Settings and configuration for the MOVR Clinical Analytics webapp.
"""

from pathlib import Path

# App metadata
APP_TITLE = "OpenMOVR App"
APP_ICON = ""  # No icon in titles
APP_VERSION = "1.0.0"
APP_STATUS = "pre-release"

# The data release this app version carries. The app's major.minor matches the release
# (app 1.0.x carries Release 1.0, app 1.1.x will carry Release 1.1). The patch number is
# for app-only fixes that change no figure. Every figure in the app comes from this
# release, so a reader can match it to the data a researcher receives.
DATA_RELEASE = "1.0"
DATA_RELEASE_TITLE = "MOVR Data Hub with USNDR Linked"
DATA_RELEASE_ISSUED = "December 2026"
DATA_RELEASE_NAME = f"{DATA_RELEASE_TITLE}, Release {DATA_RELEASE}"
DATA_CITATION = (
    "Muscular Dystrophy Association. MOVR Data Hub with USNDR Linked. Release 1.0. "
    "Data to April 1, 2025. December 2026."
)
VERSION_LABEL = f"v{APP_VERSION} ({APP_STATUS}), Data Release {DATA_RELEASE}"
VERSION_PAIRS = [
    # (app versions, data release, what changed in the data)
    ("1.0.x", "Release 1.0 (December 2026)",
     "Counts participants. Linked USNDR history added. 3,710 participants at 59 sites"),
    ("0.2 to 0.7", "Before releases were numbered",
     "Counted enrollments (3,444, then 3,743). Superseded"),
]

# Layout settings
LAYOUT = "wide"
INITIAL_SIDEBAR_STATE = "expanded"

# Page configuration
PAGE_TITLE = "OpenMOVR App"
PAGE_ICON = "📊"  # Fallback emoji; pages use logo PNG when available

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
LOGO_PNG = ASSETS_DIR / "movr_logo_clean_nobackground.png"  # MDA MOVR program logo, no longer shown
LOGO_JPG = ASSETS_DIR / "movr_logo_clean.jpg"
LOGO_MARK = ASSETS_DIR / "openmovr-mark.svg"
LOGO_WORDMARK = ASSETS_DIR / "openmovr-app-logo.svg"
DATA_DIR = PROJECT_ROOT / "data"
STATS_DIR = PROJECT_ROOT / "stats"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Cache settings
CACHE_TTL_SECONDS = 3600  # 1 hour

# Display settings
DEFAULT_TOP_N_FACILITIES = 10
MAX_TABLE_ROWS = 1000
DEFAULT_CHART_TYPE = "bar"

# Available diseases (in display order)
DISEASE_DISPLAY_ORDER = ['ALS','BMD','DMD','SMA', 'LGMD', 'FSHD','POM']

# Color schemes
# One brand ramp (tint -> blue -> navy) for every magnitude chart; see components/theme.py.
_BRAND_SEQUENTIAL = [[0.0, "#e3e7f8"], [0.45, "#8f9ce0"], [0.7, "#485cc7"], [1.0, "#10265a"]]
COLOR_SCHEMES = {k: _BRAND_SEQUENTIAL for k in (
    'disease', 'facility', 'data_availability', 'metrics', 'demographics', 'diagnosis', 'clinical')}

# Study metadata
STUDY_NAME = "MOVR Data Hub"
STUDY_PROTOCOL = "MOVR Data Hub"
STUDY_AKA = "MDA MOVR 1.0"
STUDY_START = "January 1, 2019"
STUDY_END = "April 1, 2025"
STUDY_STATUS = "Concluded"
# Naming (confirmed by the MOVR leads, 2026-12-02). The study is MDA's MOVR Data Hub
# Study, also called the MOVR Data Hub or MDA MOVR Data Hub, and also known as MDA MOVR
# 1.0. Its protocol is the MOVR Data Hub protocol. It is MDA's second study. The first
# was USNDR (2013 to 2018), which had its own protocol. Source for the history:
# the OpenMOVR website, https://openmovr.github.io/ ("Where MOVR is going").
STUDY_FULL_NAME = "MDA's MOVR Data Hub Study"
HISTORY_SOURCE_URL = "https://openmovr.github.io/"
USNDR_DEFINITION = (
    "USNDR, the United States Neuromuscular Disease Registry, was MDA's first study "
    "(2013 to 2018), run under its own protocol across 26 sites and 4 diseases. The MOVR "
    "Data Hub is MDA's second study. "
    "This release is the MOVR Data Hub with USNDR linked. Every participant has MOVR Data "
    "Hub data from January 1, 2019 on. Where a participant was also followed under USNDR, "
    "MDA linked their earlier USNDR visits, so their history is in one place. "
    "Participants with USNDR data only are not included."
)
USNDR_CAVEAT = (
    "USNDR data is included only for participants linked to the MOVR Data Hub. MDA has "
    "not reviewed the rest of the USNDR data and does not recommend using it. Any "
    "release of it will be separate."
)
RETROSPECTIVE_NOTE = (
    "The MOVR Data Hub protocol allowed participating sites to enter retrospective data in "
    "addition to data collected prospectively after enrollment. Once a participant was "
    "enrolled, sites were able to enter historical data from prior clinic visits and "
    "medical records. The only protocol requirement was that sites enter data from at "
    "least the 30 days preceding enrollment, so that a baseline was established for each "
    "participant.\n\n"
    "Beyond that 30-day minimum, the amount of retrospective data entered was left to each "
    "site PI's discretion. During site initiation visit (SIV) training, sites were told "
    "that more historical data improves the completeness of each participant's record and "
    "were encouraged to enter as much as they could. Sites differed in their capacity to "
    "do so. As a result, a few sites entered visits from before 2018, the earliest dating "
    "back to 2003, which provides a much fuller longitudinal picture for those "
    "participants. Because of this site-level discretion, the depth of retrospective data "
    "varies across sites and participants.\n\n"
    "Participants first followed under USNDR, the predecessor study, also carry their "
    "earlier USNDR visits. The MOVR Data Hub Study is dated from January 1, 2019, and "
    "visits before then are included only for participants who also have MOVR Data Hub "
    "data from 2019 on."
)

# Feature flags (for gradual rollout)
FEATURES = {
    'disease_explorer': True,
    'facility_view': True,
    'query_builder': False,  # Not yet implemented
    'report_generator': True,
    'export_data': True,
    'advanced_filters': True
}
