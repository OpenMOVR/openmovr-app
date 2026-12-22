"""
Recreate every chart in the OpenMOVR App, exactly as the app draws it.

Each page runs headless with Streamlit's own test runner (``streamlit.testing``), from the
published statistics in ``stats/``. Every figure a page passes to ``st.plotly_chart`` is
kept, so the result is the app's own figure object, not a copy of its code. Pages with a
selector (disease, topic) are run once per choice.

Used by ``notebooks/app_figures.ipynb``. Run from anywhere, the module finds the app root.
"""

from __future__ import annotations

import hashlib
import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

APP_ROOT = Path(__file__).resolve().parent.parent

COMMUNITY_TOPICS = ["overview", "clinical", "insurance", "ambulatory", "demographics", "diagnosis"]


@dataclass
class Page:
    """One app page, and how to sweep its choices."""

    name: str
    path: str
    sweep: Optional[str] = None  # "selectbox" (first selectbox) or "topic" (query param)
    dua: bool = False  # behind the DUA access gate in the app


PUBLIC_PAGES = [
    Page("Home", "app.py"),  # through the app, so its page links resolve
    Page("Data Release 1.0", "views/release.py"),
    Page("Community Snapshot", "pages/0_Community_Snapshot.py", sweep="topic"),
    Page("Disease Explorer", "pages/1_Disease_Explorer.py", sweep="selectbox"),
    Page("Facility View", "pages/2_Facility_View.py", sweep="selectbox"),
]

DUA_PAGES = [
    Page("DMD Clinical Analytics", "pages/8_DMD_Clinical_Analytics.py", dua=True),
    Page("LGMD Clinical Analytics", "pages/9_LGMD_Clinical_Analytics.py", dua=True),
    Page("ALS Clinical Analytics", "pages/10_ALS_Clinical_Analytics.py", dua=True),
    Page("SMA Clinical Analytics", "pages/11_SMA_Clinical_Analytics.py", dua=True),
]


@dataclass
class Figure:
    page: str
    choice: str
    number: int
    title: str
    key: Optional[str]
    fig: object = field(repr=False)

    @property
    def slug(self) -> str:
        text = f"{self.number:02d} {self.choice} {self.title or self.key or 'chart'}"
        return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:90]


def _title(fig) -> str:
    """The chart title, or its axis titles when the page puts the title above the chart."""
    lay = fig.layout
    for text in (lay.title.text, lay.yaxis.title.text, lay.xaxis.title.text):
        if text:
            return re.sub(r"<[^>]+>", " ", str(text)).strip()
    names = [t.name for t in fig.data if getattr(t, "name", None)]
    return names[0] if names else ""


def _run(page: Page, choice: Optional[str] = None) -> List[tuple]:
    """Run one page once and return the (key, figure) pairs it drew."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    drawn: List[tuple] = []
    original = st.plotly_chart

    def keep(fig, *args, **kwargs):
        drawn.append((kwargs.get("key"), fig))
        return original(fig, *args, **kwargs)

    st.plotly_chart = keep
    try:
        at = AppTest.from_file(str(APP_ROOT / page.path), default_timeout=180)
        if page.dua:
            at.session_state["provisioned_access"] = True
        if page.sweep == "topic" and choice:
            at.query_params["topic"] = choice
        at.run()
        if page.sweep == "selectbox" and choice and at.selectbox:
            drawn.clear()
            at.selectbox[0].set_value(choice).run()
        for exc in at.exception:
            warnings.warn(f"{page.name} ({choice}): {exc.message[:300]}")
        return drawn
    finally:
        st.plotly_chart = original


def _choices(page: Page) -> List[Optional[str]]:
    if page.sweep == "topic":
        return COMMUNITY_TOPICS
    if page.sweep == "selectbox":
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(APP_ROOT / page.path), default_timeout=180).run()
        return list(at.selectbox[0].options) if at.selectbox else [None]
    return [None]


def capture(pages: List[Page], verbose: bool = True) -> List[Figure]:
    """Run each page, once per choice, and return every distinct figure."""
    os.chdir(APP_ROOT)  # pages read stats/ and assets/ by relative path
    out: List[Figure] = []
    for page in pages:
        seen = set()
        n = 0
        for choice in _choices(page):
            for key, fig in _run(page, choice):
                digest = hashlib.md5(fig.to_json().encode()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                n += 1
                out.append(Figure(page.name, choice or "", n, _title(fig), key, fig))
        if verbose:
            print(f"{page.name}: {n} figures")
    return out


def index(figures: List[Figure]) -> pd.DataFrame:
    """One row per figure, for browsing and choosing."""
    return pd.DataFrame(
        [{"page": f.page, "choice": f.choice, "number": f.number, "title": f.title,
          "key": f.key} for f in figures]
    )


def export(
    figures: List[Figure],
    out_dir: Path,
    formats=("html", "png"),
    width: int = 1100,
    height: int = 600,
    scale: float = 2,
) -> pd.DataFrame:
    """Write every figure to ``out_dir/<page>/``. HTML always works. PNG, SVG and PDF
    need ``kaleido`` and Chrome (``pip install kaleido``, then ``plotly_get_chrome``).
    Returns the index with the file paths."""
    out_dir = Path(out_dir)
    rows: List[Dict] = []
    static_ok = True
    for f in figures:
        folder = out_dir / re.sub(r"[^a-z0-9]+", "_", f.page.lower()).strip("_")
        folder.mkdir(parents=True, exist_ok=True)
        files = []
        for fmt in formats:
            path = folder / f"{f.slug}.{fmt}"
            if fmt == "html":
                f.fig.write_html(path, include_plotlyjs="cdn")
                files.append(path.name)
            elif static_ok:
                try:
                    f.fig.write_image(path, width=width, height=height, scale=scale)
                    files.append(path.name)
                except Exception as e:  # kaleido or Chrome missing
                    static_ok = False
                    warnings.warn(
                        f"Static images skipped ({type(e).__name__}). Install kaleido and "
                        "run plotly_get_chrome, or set BROWSER_PATH to a Chrome binary."
                    )
        rows.append({"page": f.page, "choice": f.choice, "number": f.number,
                     "title": f.title, "folder": folder.name, "files": ", ".join(files)})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "index.csv", index=False)
    return table
