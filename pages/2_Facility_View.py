"""
Facility View Page

Explore facility distribution and compare facilities.
"""

import sys
from pathlib import Path

# Add both webapp and parent directory to path FIRST (before other imports)
app_dir = Path(__file__).parent.parent
# App root is parent of pages/
sys.path.insert(0, str(app_dir))
# src is in app root

import streamlit as st
import pandas as pd
import plotly.express as px

from api import StatsAPI
from components.charts import create_site_map
from components.tables import static_table
from components.sidebar import inject_global_css, render_sidebar_footer, render_page_footer, render_page_header
from utils.cache import get_cached_facility_stats, get_cached_snapshot
from config.settings import PAGE_ICON, DEFAULT_TOP_N_FACILITIES

_logo_path = Path(__file__).parent.parent / "assets" / "openmovr-mark-512.png"

# Page configuration
st.set_page_config(
    page_title="Facility View - OpenMOVR App",
    page_icon=str(_logo_path) if _logo_path.exists() else PAGE_ICON,
    layout="wide"
)

inject_global_css()
render_sidebar_footer()

render_page_header("Facility View", "Explore facility distribution and participant counts")

# Load facility data
with st.spinner("Loading facility data..."):
    try:
        facility_stats = get_cached_facility_stats()
        all_facilities = facility_stats['all_facilities']
        total_facilities = facility_stats['total_facilities']
        site_locations = facility_stats.get('site_locations', [])
    except Exception as e:
        st.error(f"Error loading facility data: {e}")
        st.stop()

_n_withheld_sites = sum(1 for f in all_facilities if f.get('patient_count') is None)
if _n_withheld_sites:
    st.info(
        f"**{_n_withheld_sites} of {total_facilities} sites show no participant count.** "
        "Their counts are withheld under the small-count rule: no figure from 1 to 10 is "
        "published, so every site with fewer than 11 participants is hidden, together with "
        "the next smallest sites so that no small count can be worked out by subtraction. "
        "Their participants are still included in every total on this page. The total "
        "participant count is the cohort total, not the sum of the site counts shown.",
        icon=":material/visibility_off:",
    )

# Summary metrics
st.markdown("---")
st.subheader("Facility Overview")

col1, col2, col3, col4 = st.columns(4)

facility_df = pd.DataFrame(all_facilities)
facility_df['patient_count'] = pd.to_numeric(facility_df['patient_count'], errors='coerce')
# Sites with a withheld count (small-count rule) are blank. Summing the rest would
# understate the total, so the total comes from the snapshot's participant count.
# Withheld sites are always the smallest (small sites plus the next smallest hidden with
# them), so the median can still be read off the published counts.
_shown = facility_df['patient_count'].dropna().sort_values().tolist()
n_withheld = int(facility_df['patient_count'].isna().sum())
try:
    total_patients = int(get_cached_snapshot()['enrollment']['total_patients'])
except Exception:
    total_patients = int(sum(_shown))
avg_patients = total_patients / total_facilities if total_facilities else 0


def _median_with_withheld(shown, k):
    n = len(shown) + k
    if n == 0:
        return None
    idx = [(n - 1) // 2, n // 2]
    if min(idx) < k:
        return None  # median falls among withheld sites
    return sum(shown[i - k] for i in idx) / 2


median_patients = _median_with_withheld(_shown, n_withheld)

with col1:
    st.metric("Total Facilities", total_facilities, help="Number of participating facilities")
with col2:
    st.metric("Total Participants", f"{total_patients:,}",
              help="All MOVR Data Hub participants. Not the sum of the site counts below, "
                   f"since {n_withheld} sites' counts are withheld under the small-count rule.")
with col3:
    st.metric("Avg Participants/Site", f"{avg_patients:.0f}", help="Average number of participants per site")
with col4:
    st.metric("Median Participants", f"{median_patients:.0f}" if median_patients is not None else "n/a",
              help="Median number of participants per site, counting the withheld sites, "
                   "which are always the smallest")

# Site Map
st.markdown("---")
st.subheader("Site Locations")

if site_locations:
    from components.charts import _prepare_site_df

    # Build disease list from actual data
    _all_ds = set()
    for s in site_locations:
        _all_ds.update((s.get("by_disease") or {}).keys())
    _disease_options = ["All Diseases"] + sorted(_all_ds)

    # Filters
    filt1, filt2 = st.columns([1, 1])
    with filt1:
        fv_top_n = st.slider(
            "Number of sites to display",
            min_value=5,
            max_value=min(60, len(site_locations)),
            value=min(20, len(site_locations)),
            step=1,
            key="fv_top_n",
        )
    with filt2:
        fv_disease = st.selectbox(
            "Filter by disease",
            options=_disease_options,
            index=0,
            key="fv_disease_filter",
        )

    fv_ds_filter = None if fv_disease == "All Diseases" else fv_disease
    fv_title = "MOVR Participating Sites"
    if fv_ds_filter:
        fv_title = f"MOVR Sites — {fv_ds_filter} Participants"

    site_map = create_site_map(
        site_locations,
        disease_filter=fv_ds_filter,
        top_n=fv_top_n,
        title=fv_title,
    )
    if site_map:
        st.plotly_chart(site_map, width="stretch")
    else:
        st.info("No sites with data for this selection.")

    # State & Region summaries (respecting current filter)
    filtered_df = _prepare_site_df(site_locations, fv_ds_filter, continental_only=True, top_n=fv_top_n)
    if filtered_df is not None and not filtered_df.empty:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### By State")
            state_counts = {}
            for _, s in filtered_df.iterrows():
                st_name = s['state']
                if st_name not in state_counts:
                    state_counts[st_name] = {"Sites": 0, "Participants": 0}
                state_counts[st_name]["Sites"] += 1
                state_counts[st_name]["Participants"] += s['patient_count']
            state_df = pd.DataFrame([
                {"State": k, "Sites": v["Sites"], "Participants": v["Participants"]}
                for k, v in state_counts.items()
            ]).sort_values("Participants", ascending=False).reset_index(drop=True)
            static_table(state_df)

        with col2:
            st.markdown("#### By Region")
            region_counts = {}
            for _, s in filtered_df.iterrows():
                rgn = s.get('region', 'Unknown') or 'Unknown'
                if rgn not in region_counts:
                    region_counts[rgn] = {"Sites": 0, "Participants": 0}
                region_counts[rgn]["Sites"] += 1
                region_counts[rgn]["Participants"] += s['patient_count']
            region_df = pd.DataFrame([
                {"Region": k, "Sites": v["Sites"], "Participants": v["Participants"]}
                for k, v in region_counts.items()
            ]).sort_values("Participants", ascending=False).reset_index(drop=True)
            static_table(region_df)
else:
    st.info("Site geographic data not available.")

# All Sites Table (anonymized)
st.markdown("---")
st.subheader("All Sites")

if site_locations:
    # Use filtered data
    table_df = _prepare_site_df(site_locations, fv_ds_filter, continental_only=True, top_n=None)

    # Search filter
    search_term = st.text_input(
        "Search sites by city or state",
        placeholder="Enter city or state...",
        key="site_search"
    )

    if table_df is not None and not table_df.empty:
        if search_term:
            table_df = table_df[
                table_df['city'].str.lower().str.contains(search_term.lower(), na=False) |
                table_df['state'].str.lower().str.contains(search_term.lower(), na=False)
            ]
            st.info(f"Found {len(table_df)} sites matching '{search_term}'")

        display_rows = []
        for i, (_, r) in enumerate(table_df.iterrows()):
            row_data = {
                "Rank": i + 1,
                "City": r["city"],
                "State": r["state"],
                "Region": r.get("region", ""),
                "Type": r.get("site_type", ""),
                "Participants": r["patient_count"],
            }
            by_ds = r.get("by_disease")
            if isinstance(by_ds, dict) and by_ds:
                row_data["Diseases"] = ", ".join(sorted(by_ds.keys()))
            display_rows.append(row_data)
        static_table(pd.DataFrame(display_rows))
    else:
        st.warning("No sites found matching your search.")
else:
    static_table(
        facility_df[['FACILITY_DISPLAY_ID', 'patient_count']].rename(
            columns={'FACILITY_DISPLAY_ID': 'Site ID', 'patient_count': 'Participants'}
        )
    )

# Distribution Analysis
st.markdown("---")
st.subheader("Site Distribution Analysis")

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Participant Count Ranges")
    bins = [10, 25, 50, 100, 200, 100000]
    labels = ['11-25', '26-50', '51-100', '101-200', '200+']
    facility_df['patient_range'] = pd.cut(facility_df['patient_count'], bins=bins, labels=labels)
    range_counts = facility_df['patient_range'].value_counts().sort_index()
    range_df = pd.DataFrame({'Participant Range': ['Withheld (small-count rule)'] + list(range_counts.index),
                             'Site Count': [n_withheld] + list(range_counts.values)})
    static_table(range_df)
    st.caption("Sites under 11 participants are withheld together with the next smallest "
               "sites, so no small count can be worked out.")

with col2:
    st.markdown("#### Key Statistics")
    stats_data = {
        'Metric': ['Smallest Site', 'Largest Site', 'Average Size', 'Median Size',
                   'Sites with a withheld count', 'Total Participants'],
        'Value': [
            "Withheld (small-count rule)" if n_withheld else f"{int(min(_shown))} participants",
            f"{int(max(_shown)):,} participants" if _shown else "n/a",
            f"{avg_patients:.1f} participants",
            f"{median_patients:.0f} participants" if median_patients is not None else "n/a",
            f"{n_withheld}",
            f"{total_patients:,} participants",
        ]
    }
    static_table(pd.DataFrame(stats_data))

# ===================================================================
# RECRUITMENT OVER TIME BY STATE
# ===================================================================
st.markdown("---")
st.subheader("Recruitment Over Time")

try:
    _snapshot = get_cached_snapshot()
    timeline = _snapshot.get('enrollment_timeline', {})
    if timeline.get('by_disease_quarter'):
        from components.enrollment import cumulative_chart, new_enrollment_chart, timeline_caption
        col_cumul, col_new = st.columns(2)
        with col_cumul:
            cumulative_chart(timeline, key="facility_enroll_cumul")
        with col_new:
            new_enrollment_chart(timeline, key="facility_enroll_new")
        st.caption(timeline_caption(timeline, _snapshot.get('metadata')))
    else:
        st.info("Enrollment timeline data not available in snapshot.")
except Exception as e:
    st.info(f"Recruitment timeline not available: {e}")

# Footer
render_page_footer()
