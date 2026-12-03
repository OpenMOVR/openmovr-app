"""
OpenMOVR visual identity for the app, matching https://openmovr.github.io.

Brand colors come from the website's CSS. The categorical chart palette starts from the
brand blue and was checked with a color-vision-deficiency validator (adjacent pairs:
worst CVD Delta E 11.8, normal-vision Delta E 20.5; all inside the lightness band).
Four slots sit below 3:1 contrast on white, so charts that use them carry a legend,
direct labels or a table beside them.

Importing this module registers the "openmovr" Plotly template and makes it the
default, so every chart picks up the fonts, colors and quiet axes.
"""

import plotly.graph_objects as go
import plotly.io as pio

# Brand (website CSS custom properties)
NAVY = "#10265a"
NAVY_DEEP = "#0a1a40"
BLUE = "#485cc7"
BLUE_INK = "#3546a8"
SKY = "#1e93d2"
GOLD = "#f1b434"
INK = "#141b2d"
BODY = "#3a4357"
MUTED = "#5f687c"
LINE = "#e2e6ee"
PAPER = "#f6f7fa"
TINT = "#eef1fb"
NEUTRAL = "#c4c9d4"  # "other" / comparison bars

# Categorical slots, in validated order. Assign in order, never cycle.
CATEGORICAL = ["#485cc7", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]

# Color follows the disease, never its rank or the filter.
DISEASE_COLORS = {
    "ALS": CATEGORICAL[0], "DMD": CATEGORICAL[1], "SMA": CATEGORICAL[2],
    "LGMD": CATEGORICAL[3], "FSHD": CATEGORICAL[4], "BMD": CATEGORICAL[5],
    "Pompe": CATEGORICAL[6], "POM": CATEGORICAL[6],
}

# One hue, light to dark (tint -> brand blue -> navy), for magnitude.
SEQUENTIAL = [[0.0, "#e3e7f8"], [0.45, "#8f9ce0"], [0.7, BLUE], [1.0, NAVY]]

FONT = "Inter, -apple-system, Segoe UI, Roboto, sans-serif"

pio.templates["openmovr"] = go.layout.Template(
    layout=dict(
        font=dict(family=FONT, color=BODY, size=13),
        title=dict(font=dict(family=FONT, color=INK, size=15)),
        colorway=CATEGORICAL,
        colorscale=dict(sequential=SEQUENTIAL),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor=LINE, linecolor=LINE, zerolinecolor=LINE, tickcolor=LINE),
        yaxis=dict(gridcolor=LINE, linecolor=LINE, zerolinecolor=LINE, tickcolor=LINE),
        legend=dict(font=dict(color=BODY)),
        hoverlabel=dict(font=dict(family=FONT)),
        bargap=0.25,
    )
)
pio.templates.default = "plotly_white+openmovr"
