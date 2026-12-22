"""
OpenMOVR App, entry point.

    streamlit run app.py

Defines the navigation. Pages are grouped by who can use them, and every page keeps the
URL it had before v0.6.0 (for example /Community_Snapshot), so published links and
citations still resolve.
"""

import sys
from pathlib import Path

app_dir = Path(__file__).parent
sys.path.insert(0, str(app_dir))

import streamlit as st  # noqa: E402

from config.settings import PAGE_TITLE, PAGE_ICON, LAYOUT, INITIAL_SIDEBAR_STATE  # noqa: E402

_logo_path = app_dir / "assets" / "openmovr-mark-512.png"
st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=str(_logo_path) if _logo_path.exists() else PAGE_ICON,
    layout=LAYOUT,
    initial_sidebar_state=INITIAL_SIDEBAR_STATE,
)


def _page(path, title, url, icon, default=False):
    return st.Page(path, title=title, url_path=url, icon=icon, default=default)


navigation = st.navigation({
    "Start here": [
        _page("views/home.py", "Home", "", ":material/home:", default=True),
        _page("views/release.py", "Data Release 1.0", "Data_Release", ":material/dataset:"),
    ],
    "Public data": [
        _page("pages/0_Community_Snapshot.py", "Community Snapshot", "Community_Snapshot", ":material/insights:"),
        _page("pages/1_Disease_Explorer.py", "Disease Explorer", "Disease_Explorer", ":material/biotech:"),
        _page("pages/2_Facility_View.py", "Facility View", "Facility_View", ":material/map:"),
        _page("pages/3_Data_Dictionary.py", "Data Dictionary", "Data_Dictionary", ":material/menu_book:"),
        _page("pages/4_About.py", "About", "About", ":material/info:"),
    ],
    "DUA required": [
        _page("pages/5_Sign_the_DUA.py", "Sign the DUA", "Sign_the_DUA", ":material/lock_open:"),
        _page("pages/8_DMD_Clinical_Analytics.py", "DMD Clinical Analytics", "DMD_Clinical_Analytics", ":material/lock:"),
        _page("pages/9_LGMD_Clinical_Analytics.py", "LGMD Clinical Analytics", "LGMD_Clinical_Analytics", ":material/lock:"),
        _page("pages/10_ALS_Clinical_Analytics.py", "ALS Clinical Analytics", "ALS_Clinical_Analytics", ":material/lock:"),
        _page("pages/11_SMA_Clinical_Analytics.py", "SMA Clinical Analytics", "SMA_Clinical_Analytics", ":material/lock:"),
        _page("pages/6_Site_Analytics.py", "Site Analytics", "Site_Analytics", ":material/lock:"),
        _page("pages/7_Download_Center.py", "Download Center", "Download_Center", ":material/lock:"),
    ],
})
# A clear way back to the website, on every page, right under the page list
st.sidebar.page_link("https://openmovr.github.io", label="OpenMOVR website",
                     icon=":material/arrow_back:")
navigation.run()
