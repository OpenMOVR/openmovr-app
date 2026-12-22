"""
Shared sidebar branding, CSS, and footer for all pages.

Call ``inject_global_css()`` once at the top of every page (after
``st.set_page_config``) and ``render_sidebar_footer()`` at the end of
each page's sidebar block to keep the navigation consistent.
"""

import base64

import streamlit as st

from config.settings import (
    LOGO_MARK, LOGO_WORDMARK, APP_VERSION, STUDY_NAME, DATA_RELEASE_NAME, VERSION_LABEL,
)
from config.contact import (
    ADMIN_NAME, ADMIN_EMAIL, DEVELOPER_NAME, DEVELOPER_EMAIL,
    SHOW_DEVELOPER_CONTACT, SHOW_FEEDBACK_BUTTON, FEEDBACK_FORM_URL,
    FEEDBACK_FORM_ENABLED
)


def _banner_provenance() -> dict:
    """Read data-provenance dates out of the statistics snapshot.

    Returns ``{}`` if the snapshot is unavailable so the banner degrades to
    its generic form rather than failing the page.
    """
    try:
        from utils.cache import get_cached_snapshot
        snapshot = get_cached_snapshot()
        meta = snapshot.get("metadata", {})
        cohort = snapshot.get("community_profile", {}).get("cohort", {})
    except Exception:
        return {}

    generated = str(meta.get("generated_timestamp", ""))[:10]
    return {
        "generated": generated,
        "enrollment_last": cohort.get("enrollment_last"),
        "participants": cohort.get("participants"),
        "facilities": cohort.get("facilities"),
    }


def _render_provenance_banner() -> None:
    """Render the data-provenance banner at the top of every page.

    This banner is what a reader citing a figure from this app relies on, so
    it states three separate dates and never conflates them:

    * the data extract -- what the numbers describe
    * the generation date -- when the aggregates were computed
    * the access date -- supplied by the reader, not by us

    The app being a prototype is a statement about the interface, not about
    the underlying registry data, and is worded so it cannot be read as
    casting doubt on the figures themselves.
    """
    p = _banner_provenance()

    if p.get("enrollment_last") and p.get("generated"):
        scope = (
            f"Aggregated statistics from the MDA {STUDY_NAME} Study"
        )
        if p.get("participants"):
            scope += (
                f", {p['participants']:,} participants"
            )
            if p.get("facilities"):
                scope += f" at {p['facilities']} clinical sites"
        provenance = (
            f"<strong>Data:</strong> <a href='/Data_Release' target='_self' "
            f"style='color:#3546a8;'>{DATA_RELEASE_NAME}</a>, participants enrolled "
            f"through {p['enrollment_last']}. "
            f"<strong>Statistics generated:</strong> {p['generated']}. "
            f"<strong>App:</strong> {VERSION_LABEL}."
        )
    else:
        scope = f"Aggregated statistics from the MDA {STUDY_NAME} Study"
        provenance = (
            f"<strong>Data:</strong> {DATA_RELEASE_NAME}. "
            "Generation dates are on the Community Snapshot page."
        )

    feedback_button = ""
    if SHOW_FEEDBACK_BUTTON and FEEDBACK_FORM_ENABLED:
        feedback_button = f'''
        <div style="text-align: center; margin-top: 8px;">
            <a href="{FEEDBACK_FORM_URL}" target="_blank"
               style="display: inline-block; padding: 0.3rem 0.8rem;
                      background-color: #485cc7; color: white;
                      text-decoration: none; border-radius: 4px;
                      font-size: 0.8em;">
                Report Issue or Feedback
            </a>
        </div>
        '''

    st.markdown(
        f"""
        <div style='border-left: 3px solid #f1b434; background: #f6f7fa;
        padding: 10px 16px; border-radius: 0 6px 6px 0; margin: 0 0 1.5rem 0;
        font-size: 0.82em; color: #3a4357; line-height: 1.6;'>
        <span style='color:#10265a; font-weight:600;'>{scope}.</span> {provenance}<br>
        <span style='color: #5f687c;'>
        <strong style='color:#10265a;'>Preview.</strong> The OpenMOVR App is from MDA's MOVR team and is still in development.
        Pre-computed aggregates only. No individual-level data is connected or displayed,
        and no count from 1 to 10 is shown. Denominators and definitions are on each page.
        </span>
        {feedback_button}
        </div>
        """,
        unsafe_allow_html=True,
    )


def inject_global_css() -> None:
    """Shared styling and the data provenance banner, for every page.

    Colors and fonts come from .streamlit/config.toml and components/theme.py, which
    follow the OpenMOVR website. The logo is set once with st.logo in app.py.
    """
    st.logo(str(LOGO_WORDMARK), size="large", link="https://openmovr.github.io",
            icon_image=str(LOGO_MARK))
    st.markdown(
        """
        <style>
        /* Page width and rhythm */
        [data-testid="stMainBlockContainer"] { max-width: 1180px; padding-top: 2.5rem; }
        .stApp h1, .stApp h2, .stApp h3,
        .stApp [data-testid="stHeading"] h1, .stApp [data-testid="stHeading"] h2,
        .stApp [data-testid="stHeading"] h3, .stApp [data-testid="stMarkdownContainer"] h1,
        .stApp [data-testid="stMarkdownContainer"] h2, .stApp [data-testid="stMarkdownContainer"] h3 {
            font-family: "Source Serif 4", Georgia, serif !important;
            font-weight: 600 !important; color: #10265a !important; letter-spacing: -0.005em; }

        /* Metric tiles: serif numbers, like the website's "at a glance" panel */
        .stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricValue"] * {
            font-family: "Source Serif 4", Georgia, serif !important;
            color: #10265a !important; font-weight: 600 !important; }
        [data-testid="stMetricLabel"] { color: #5f687c; }

        /* Static tables */
        .clean-table { width: 100%; border-collapse: collapse; font-size: 0.88em; }
        .clean-table th { text-align: left; padding: 6px 10px; color: #10265a;
            border-bottom: 2px solid #e2e6ee; font-weight: 600; }
        .clean-table td { padding: 6px 10px; border-bottom: 1px solid #eef0f4; }

        /* Sidebar section labels (st.navigation) */
        [data-testid="stNavSectionHeader"] { color: #5f687c; font-size: 0.72rem;
            text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    _render_provenance_banner()


def render_sidebar_footer() -> None:
    """Render the shared sidebar footer (contact + feedback + logo).

    Call this at the *end* of your ``with st.sidebar:`` block (or after
    all page-specific sidebar widgets) so the footer sits below filters.
    """
    st.sidebar.markdown("---")
    
    # Feedback button for clinicians
    if SHOW_FEEDBACK_BUTTON:
        if FEEDBACK_FORM_ENABLED:
            st.sidebar.markdown(
                f"""
                <div style='text-align: center; margin-bottom: 0.5rem;'>
                    <a href="{FEEDBACK_FORM_URL}" target="_blank" 
                       style="display: inline-block; padding: 0.4rem 1rem; 
                              background-color: #485cc7; color: white; 
                              text-decoration: none; border-radius: 4px;
                              font-size: 0.85em;">
                        Report Issue or Feedback
                    </a>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            # Show email button if form not set up yet
            st.sidebar.markdown(
                f"""
                <div style='text-align: center; margin-bottom: 0.5rem;'>
                    <a href="mailto:{ADMIN_EMAIL}?subject=OpenMOVR App Feedback" 
                       style="display: inline-block; padding: 0.4rem 1rem; 
                              background-color: #485cc7; color: white; 
                              text-decoration: none; border-radius: 4px;
                              font-size: 0.85em;">
                        Send Feedback
                    </a>
                </div>
                """,
                unsafe_allow_html=True
            )
    
    # Contact information
    contact_html = f"""
        <div style='text-align: center; font-size: 0.75em; color: #999;'>
            Data/Support: <a href="mailto:{ADMIN_EMAIL}">{ADMIN_EMAIL}</a>
    """
    
    if SHOW_DEVELOPER_CONTACT:
        contact_html += f"""<br>OpenMOVR Initiative: <a href="mailto:{DEVELOPER_EMAIL}">{DEVELOPER_EMAIL}</a>"""
    
    contact_html += "</div>"
    
    st.sidebar.markdown(contact_html, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str = "") -> None:
    """Page title and a one-line subtitle. The brand is in the sidebar logo."""
    st.title(title)
    if subtitle:
        st.markdown(
            f"<p style='font-size:1.15rem; color:#3a4357; margin:-0.5rem 0 1.25rem 0;'>"
            f"{subtitle}</p>",
            unsafe_allow_html=True,
        )


def render_page_footer() -> None:
    """Render the shared page footer (data source, version, contact).

    Call this at the bottom of every page to keep footers consistent.
    """
    st.markdown("---")
    
    footer_html = (
        f"<div style='text-align: center; color: #888; font-size: 0.85em;'>"
        f"Data Source: <a href='https://mdausa.tfaforms.net/389761' target='_blank' "
        f"style='color: #3546a8;'>MDA {STUDY_NAME} Study</a><br>"
        f"Independently built via the "
        f"<a href='https://openmovr.github.io' target='_blank' "
        f"style='color: #3546a8;'>OpenMOVR Initiative</a><br>"
        f"{VERSION_LABEL}<br>"
        f"Data/Support: <a href='mailto:{ADMIN_EMAIL}' style='color: #999;'>{ADMIN_EMAIL}</a>"
    )
    
    if SHOW_DEVELOPER_CONTACT:
        footer_html += f" | OpenMOVR: <a href='mailto:{DEVELOPER_EMAIL}' style='color: #999;'>{DEVELOPER_EMAIL}</a>"
    
    footer_html += "</div>"
    
    st.markdown(footer_html, unsafe_allow_html=True)
