"""Shared visual theme for every chart in this project (dashboard +
notebook), so a recruiter sees one consistent design system rather than
default-matplotlib blue/orange everywhere.

Palette is a validated, colorblind-safe categorical/status/sequential
set (fixed hue order -- never cycled/reassigned when a filter changes
series count).
"""

CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]

SEQUENTIAL_BLUE = ["#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]

STATUS = {
    "good": "#0ca30c",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
}

# maps this project's urgency labels onto the fixed status roles
URGENCY_COLOR = {
    "OK": STATUS["good"],
    "MEDIUM - reorder now": STATUS["warning"],
    "HIGH - below safety stock": STATUS["serious"],
    "CRITICAL - stocked out": STATUS["critical"],
}

CHROME = {
    "surface": "#fcfcfb",
    "page": "#f9f9f7",
    "text_primary": "#0b0b0b",
    "text_secondary": "#52514e",
    "muted": "#898781",
    "gridline": "#e1e0d9",
    "baseline": "#c3c2b7",
}


def apply_matplotlib_theme():
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": CHROME["surface"],
            "axes.facecolor": CHROME["surface"],
            "axes.edgecolor": CHROME["baseline"],
            "axes.labelcolor": CHROME["text_primary"],
            "axes.grid": True,
            "grid.color": CHROME["gridline"],
            "grid.linewidth": 0.6,
            "text.color": CHROME["text_primary"],
            "xtick.color": CHROME["text_secondary"],
            "ytick.color": CHROME["text_secondary"],
            "axes.prop_cycle": plt.cycler(color=CATEGORICAL),
            "font.family": "sans-serif",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plotly_template():
    import plotly.graph_objects as go
    import plotly.io as pio

    template = go.layout.Template()
    template.layout.colorway = CATEGORICAL
    template.layout.plot_bgcolor = CHROME["surface"]
    template.layout.paper_bgcolor = CHROME["surface"]
    template.layout.font = dict(color=CHROME["text_primary"], family="system-ui, -apple-system, Segoe UI, sans-serif")
    template.layout.xaxis = dict(gridcolor=CHROME["gridline"], linecolor=CHROME["baseline"], zerolinecolor=CHROME["baseline"])
    template.layout.yaxis = dict(gridcolor=CHROME["gridline"], linecolor=CHROME["baseline"], zerolinecolor=CHROME["baseline"])
    pio.templates["supply_chain"] = template
    pio.templates.default = "supply_chain"
    return template
