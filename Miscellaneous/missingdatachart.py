# ============================================================
# BRFSS 2025 Capstone
# Missing Data Descriptive Statistics Visualizations
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path

# ============================================================
# 1. DATA
# ============================================================

N = 348178

df = pd.DataFrame({
    "Domain": [
        "Socioeconomic",
        "Health behaviors",
        "Functional limitations",
        "Healthcare access",
        "Demographics",
        "Chronic conditions",
        "General health",
        "Geography"
    ],

    "Missing_N": [
        73140,
        58670,
        22210,
        21535,
        12210,
        10774,
        8769,
        194
    ],

    "No_Depression": [
        22.0,
        17.5,
        6.5,
        6.4,
        3.7,
        2.8,
        2.5,
        0.1
    ],

    "Depression": [
        17.3,
        14.4,
        6.0,
        5.3,
        2.8,
        4.0,
        2.5,
        0.0
    ]
})

# Calculate exact missingness percentages

df["Overall"] = df["Missing_N"] / N * 100

df["Complete_N"] = N - df["Missing_N"]

df["Complete_Percent"] = 100 - df["Overall"]

# Output directory

output_dir = Path.home() / "Downloads"

# ============================================================
# 2. PRESENTATION FORMATTING
# ============================================================

NAVY = "#173D5D"
TEAL = "#267B93"
LIGHT_GRAY = "#E0E5EB"
ORANGE = "#E69F45"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 13,
    "axes.labelcolor": NAVY,
    "text.color": NAVY,
    "axes.edgecolor": NAVY,
    "figure.facecolor": "white"
})

# ============================================================
# 3. DONUT CHARTS: MISSINGNESS BY DOMAIN
# ============================================================

fig, axes = plt.subplots(
    2, 4,
    figsize=(16, 9),
    facecolor="white"
)

axes = axes.flatten()

for ax, (_, row) in zip(axes, df.iterrows()):

    values = [
        row["Missing_N"],
        row["Complete_N"]
    ]

    ax.pie(
        values,
        colors=[TEAL, LIGHT_GRAY],
        startangle=90,
        counterclock=False,
        wedgeprops={
            "width": 0.28,
            "edgecolor": "white",
            "linewidth": 0
        }
    )

    # Missingness percentage

    ax.text(
        0, 0.10,
        f"{row['Overall']:.1f}%",
        ha="center",
        va="center",
        fontsize=27,
        fontweight="bold",
        color=NAVY
    )

    # Missing respondent count

    ax.text(
        0, -0.18,
        f"{row['Missing_N']:,.0f}",
        ha="center",
        va="center",
        fontsize=15,
        color="#555555"
    )

    ax.set_title(
        row["Domain"],
        fontsize=17,
        fontweight="bold",
        color=NAVY,
        pad=10
    )

    ax.set_aspect("equal")

# Main title

fig.suptitle(
    "Missing Data Across Predictor Domains",
    fontsize=28,
    fontweight="bold",
    color=NAVY,
    y=0.97
)

# Subtitle

fig.text(
    0.5, 0.91,
    "2025 BRFSS Analytical Cohort (N = 348,178)",
    ha="center",
    fontsize=17,
    color="#555555"
)

# Shared legend

legend_elements = [
    Patch(
        facecolor=TEAL,
        label="At least one missing predictor"
    ),
    Patch(
        facecolor=LIGHT_GRAY,
        label="Complete within domain"
    )
]

fig.legend(
    handles=legend_elements,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.075),
    ncol=2,
    frameon=False,
    fontsize=15
)

# Statistical footnote

fig.text(
    0.5, 0.035,
    "Note: Predictor domains overlap. "
    "Percentages are calculated separately within each domain.",
    ha="center",
    fontsize=12,
    color="#666666"
)

fig.subplots_adjust(
    left=0.03,
    right=0.97,
    top=0.83,
    bottom=0.16,
    hspace=0.35,
    wspace=0.15
)

# Save high-resolution PNG

donut_path = (
    output_dir /
    "BRFSS2025_Missingness_Donut_Charts.png"
)

fig.savefig(
    donut_path,
    dpi=300,
    facecolor="white"
)

plt.show()

print(f"Donut chart saved to:\n{donut_path}")

# ============================================================
# 4. GROUPED BAR CHART:
# MISSINGNESS BY DEPRESSION STATUS
# ============================================================

fig, ax = plt.subplots(
    figsize=(16, 9),
    facecolor="white"
)

y = np.arange(len(df))

bar_height = 0.24

# Overall missingness

bars1 = ax.barh(
    y - bar_height,
    df["Overall"],
    height=bar_height,
    color=NAVY,
    label="Overall"
)

# No depression

bars2 = ax.barh(
    y,
    df["No_Depression"],
    height=bar_height,
    color=TEAL,
    label="No depression"
)

# Depression

bars3 = ax.barh(
    y + bar_height,
    df["Depression"],
    height=bar_height,
    color=ORANGE,
    label="Depression"
)

# Percentage labels

for bars in [bars1, bars2, bars3]:

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=5,
        fontsize=12
    )

# Axis formatting

ax.set_yticks(y)

ax.set_yticklabels(
    df["Domain"],
    fontsize=15
)

ax.invert_yaxis()

ax.set_xlabel(
    "Respondents with at least one missing predictor (%)",
    fontsize=16,
    fontweight="bold",
    labelpad=15
)

ax.set_xlim(0, 26)

ax.set_xticks(np.arange(0, 26, 5))

ax.grid(
    axis="x",
    linestyle="--",
    alpha=0.25
)

ax.set_axisbelow(True)

for spine in ["top", "right", "left"]:
    ax.spines[spine].set_visible(False)

ax.tick_params(axis="y", length=0)

# Title and subtitle

fig.suptitle(
    "Missingness Across Predictor Domains by Depression Status",
    fontsize=25,
    fontweight="bold",
    color=NAVY,
    y=0.97
)

fig.text(
    0.5, 0.915,
    "2025 BRFSS | N = 348,178",
    ha="center",
    fontsize=17,
    color="#555555"
)

# Legend

ax.legend(
    loc="lower right",
    fontsize=14,
    frameon=False
)

# Footnote

fig.text(
    0.5, 0.025,
    "Unweighted percentages calculated within each outcome group. "
    "Predictor domains are not mutually exclusive.",
    ha="center",
    fontsize=12,
    color="#666666"
)

fig.subplots_adjust(
    left=0.22,
    right=0.95,
    top=0.87,
    bottom=0.13
)

# Save high-resolution PNG

bar_path = (
    output_dir /
    "BRFSS2025_Missingness_by_Depression_Status.png"
)

fig.savefig(
    bar_path,
    dpi=300,
    facecolor="white"
)

plt.show()

print(f"Grouped bar chart saved to:\n{bar_path}")

print("\nVisualization completed successfully.")







import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd
from pathlib import Path

# ============================================================
# 1. DATA
# ============================================================

N = 348178

df = pd.DataFrame({
    "Domain": [
        "Socioeconomic",
        "Health behaviors",
        "Functional limitations",
        "Healthcare access"
    ],
    "Missing_N": [
        73140,
        58670,
        22210,
        21535
    ]
})

df["Missing_Percent"] = df["Missing_N"] / N * 100
df["Complete_N"] = N - df["Missing_N"]

# ============================================================
# 2. OUTPUT LOCATION
# ============================================================

output_path = (
    Path.home() / "Downloads" /
    "BRFSS_Top4_Missingness_Donut.png"
)

# ============================================================
# 3. PRESENTATION FORMATTING
# ============================================================

missing_color = "#267B93"
complete_color = "#E0E5EB"
title_color = "#173D5D"
text_color = "#444444"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 14,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "text.color": title_color
})

# ============================================================
# 4. CREATE FIGURE (16:9 POWERPOINT FORMAT)
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(16, 9),
    facecolor="white"
)

axes = axes.flatten()

# ============================================================
# 5. CREATE DONUT CHARTS
# ============================================================

for ax, (_, row) in zip(axes, df.iterrows()):

    values = [
        row["Missing_N"],
        row["Complete_N"]
    ]

    ax.pie(
        values,
        colors=[missing_color, complete_color],
        startangle=90,
        counterclock=False,
        radius=1.0,
        wedgeprops={
            "width": 0.27,
            "edgecolor": "white",
            "linewidth": 1.5
        }
    )

    # Percentage in the center
    ax.text(
        0, 0.13,
        f"{row['Missing_Percent']:.1f}%",
        ha="center",
        va="center",
        fontsize=34,
        fontweight="bold",
        color=title_color
    )

    # Number of respondents with missing data
    ax.text(
        0, -0.17,
        f"n = {row['Missing_N']:,}",
        ha="center",
        va="center",
        fontsize=15,
        color=text_color
    )

    # Domain title
    ax.set_title(
        row["Domain"],
        fontsize=19,
        fontweight="bold",
        color=title_color,
        pad=12
    )

    # Keep all donuts the same size
    ax.set_aspect("equal")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)

    ax.axis("off")

# ============================================================
# 6. MAIN TITLE AND SUBTITLE
# ============================================================

fig.suptitle(
    "Predictor Domains With Missing Data",
    fontsize=29,
    fontweight="bold",
    color=title_color,
    y=0.965
)

fig.text(
    0.5, 0.910,
    "2025 BRFSS Analytical Cohort (N = 348,178)",
    ha="center",
    va="center",
    fontsize=17,
    color=text_color
)

# ============================================================
# 7. SHARED LEGEND
# ============================================================

legend_elements = [
    Patch(
        facecolor=missing_color,
        edgecolor="none",
        label="At least one missing predictor"
    ),
    Patch(
        facecolor=complete_color,
        edgecolor="none",
        label="Complete within domain"
    )
]

fig.legend(
    handles=legend_elements,
    loc="center",
    bbox_to_anchor=(0.5, 0.090),
    ncol=2,
    frameon=False,
    fontsize=15,
    handlelength=1.6,
    handleheight=1.2,
    handletextpad=0.7,
    columnspacing=3.0
)

# ============================================================
# 8. STATISTICAL FOOTNOTE
# ============================================================

fig.text(
    0.5, 0.035,
    "Note: Predictor domains overlap. Missingness percentages "
    "are calculated separately for each domain.",
    ha="center",
    va="center",
    fontsize=12,
    color="black"
)

# ============================================================
# 9. MANUAL SPACING
# ============================================================

# Explicit spacing prevents title, legend, and footnote overlap

fig.subplots_adjust(
    left=0.16,
    right=0.84,
    top=0.845,
    bottom=0.145,
    wspace=0.18,
    hspace=0.38
)

# ============================================================
# 10. SAVE HIGH-RESOLUTION IMAGE
# ============================================================

fig.savefig(
    output_path,
    dpi=300,
    facecolor="white",
    transparent=False
)

print(f"Saved figure to:\n{output_path}")

# Display figure
plt.show()