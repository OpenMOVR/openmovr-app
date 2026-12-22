# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Recreate the OpenMOVR App's figures
#
# This notebook redraws every chart in the OpenMOVR App and saves each one as an
# interactive HTML file and a PNG, ready for a slide, poster or paper.
#
# It runs each page of the app headless, from the published statistics in `stats/`,
# and keeps the figures the page draws. Each one is the app's own figure, with the same
# data, labels and OpenMOVR styling, so nothing is copied by hand and nothing can drift.
#
# Every figure comes from MOVR Data Hub with USNDR Linked, Release 1.0. The statistics
# are aggregates, with counts under 11 already withheld. No participant data is used.
#
# Setup, from the app folder
#
# ```bash
# pip install -r requirements.txt -r notebooks/requirements.txt
# plotly_get_chrome          # once, for PNG export
# jupyter lab notebooks/app_figures.ipynb
# ```

# %%
import sys
from pathlib import Path

ROOT = Path.cwd() if (Path.cwd() / "app.py").exists() else Path.cwd().parent
sys.path[:0] = [str(ROOT), str(ROOT / "notebooks")]

import logging

logging.getLogger("streamlit").setLevel(logging.ERROR)

import figure_capture as fc
from config.settings import DATA_CITATION, VERSION_LABEL

print(VERSION_LABEL)
print(DATA_CITATION)

# %% [markdown]
# ## Choose what to recreate
#
# The public pages are the ones anyone can open. The four disease Clinical Analytics
# pages sit behind the data use agreement in the app, so they are off by default. Set
# `INCLUDE_DUA_PAGES = True` only if you have access and are keeping the images within
# the terms of the agreement.

# %%
INCLUDE_DUA_PAGES = False
OUT_DIR = fc.APP_ROOT / "figures_out"  # git ignores this folder
FORMATS = ("html", "png")  # add "svg" or "pdf" for print

pages = fc.PUBLIC_PAGES + (fc.DUA_PAGES if INCLUDE_DUA_PAGES else [])
[p.name for p in pages]

# %% [markdown]
# ## Run the pages
#
# Pages with a selector run once per choice, every disease on Disease Explorer and
# Facility View, every topic on Community Snapshot. This takes a minute or two.

# %%
figures = fc.capture(pages)
catalog = fc.index(figures)
print(f"{len(figures)} figures")
catalog.groupby("page", sort=False).size().rename("figures")

# %%
catalog

# %% [markdown]
# ## Look at one
#
# Pick a row number from the table. Each figure is a Plotly figure, so you can change it
# before you save it, for example a larger font for a slide.

# %%
fig = figures[0].fig
fig

# %%
import plotly.graph_objects as go

slide = go.Figure(fig)  # a copy, the original stays as the app draws it
slide.update_layout(font_size=18)
slide

# %% [markdown]
# ## Save them all
#
# Each page gets a folder, with one HTML and one PNG per figure, and `index.csv` lists
# them. HTML always works. PNG needs `kaleido` and Chrome, and is skipped with a warning
# if they are missing.

# %%
saved = fc.export(figures, OUT_DIR, formats=FORMATS)
print(f"Saved to {OUT_DIR}")
saved.head(20)

# %% [markdown]
# ## Cite the data
#
# Put the citation with any figure you use.

# %%
print(DATA_CITATION)
