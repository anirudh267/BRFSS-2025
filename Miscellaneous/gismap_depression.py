# ============================================================
# BRFSS 2025: State-Level Depression Prevalence GIS Heatmap
# Survey-weighted prevalence with 95% confidence intervals
# ============================================================

import pandas as pd
import plotly.graph_objects as go
from pathlib import Path

# ============================================================
# 1. FILE PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
file_path = (
    PROJECT_ROOT
    / "BRFSS2025_AllStates_Descriptives (3).xlsx"
)

output_dir = file_path.parent

# Check whether the file exists
if not file_path.is_file():
    raise FileNotFoundError(
        f"Excel workbook not found:\n{file_path}"
    )

print("Excel workbook found successfully.")

# ============================================================
# 2. READ SURVEY-WEIGHTED STATE-LEVEL RESULTS
# ============================================================

with pd.ExcelFile(file_path) as workbook:

    print("\nAvailable worksheets:")
    print(workbook.sheet_names)

    if "Dep_State_Weighted" not in workbook.sheet_names:
        raise ValueError(
            "The Dep_State_Weighted worksheet was not found."
        )

    raw = pd.read_excel(
        workbook,
        sheet_name="Dep_State_Weighted",
        header=None
    )

print("\nWorkbook loaded successfully.")
print("Worksheet dimensions:", raw.shape)

# Extract relevant columns from SAS SURVEYFREQ output

df = raw.iloc[12:, [0, 1, 2, 9, 10, 11, 12]].copy()

df.columns = [
    "State",
    "Depression",
    "Frequency",
    "Prevalence",
    "Standard_Error",
    "Lower_CI",
    "Upper_CI"
]

# Forward-fill state names

df["State"] = df["State"].ffill()

# Clean state names

df["State"] = (
    df["State"]
    .astype(str)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Clean depression status

df["Depression"] = (
    df["Depression"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Retain depression-positive rows only

df = df[
    (df["Depression"] == "yes") &
    (df["State"].str.lower() != "total")
].copy()

# Convert statistical columns to numeric values

numeric_cols = [
    "Frequency",
    "Prevalence",
    "Standard_Error",
    "Lower_CI",
    "Upper_CI"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df = df.dropna(
    subset=["Prevalence"]
).copy()

# Check whether data were extracted

if df.empty:
    raise ValueError(
        "No state-level depression prevalence data were extracted. "
        "Check the worksheet structure."
    )

# ============================================================
# 3. STATE ABBREVIATIONS
# ============================================================

state_abbreviations = {
    "Alabama": "AL",
    "Alaska": "AK",
    "Arizona": "AZ",
    "Arkansas": "AR",
    "California": "CA",
    "Colorado": "CO",
    "Connecticut": "CT",
    "Delaware": "DE",
    "District of Columbia": "DC",
    "Florida": "FL",
    "Georgia": "GA",
    "Hawaii": "HI",
    "Idaho": "ID",
    "Illinois": "IL",
    "Indiana": "IN",
    "Iowa": "IA",
    "Kansas": "KS",
    "Kentucky": "KY",
    "Louisiana": "LA",
    "Maine": "ME",
    "Maryland": "MD",
    "Massachusetts": "MA",
    "Michigan": "MI",
    "Minnesota": "MN",
    "Mississippi": "MS",
    "Missouri": "MO",
    "Montana": "MT",
    "Nebraska": "NE",
    "Nevada": "NV",
    "New Hampshire": "NH",
    "New Jersey": "NJ",
    "New Mexico": "NM",
    "New York": "NY",
    "North Carolina": "NC",
    "North Dakota": "ND",
    "Ohio": "OH",
    "Oklahoma": "OK",
    "Oregon": "OR",
    "Pennsylvania": "PA",
    "Rhode Island": "RI",
    "South Carolina": "SC",
    "South Dakota": "SD",
    "Tennessee": "TN",
    "Texas": "TX",
    "Utah": "UT",
    "Vermont": "VT",
    "Virginia": "VA",
    "Washington": "WA",
    "West Virginia": "WV",
    "Wisconsin": "WI",
    "Wyoming": "WY"
}

# Handle possible alternative names for Washington, DC

df["State"] = df["State"].replace({
    "Washington DC": "District of Columbia",
    "Washington D.C.": "District of Columbia",
    "Washington, DC": "District of Columbia",
    "Washington, D.C.": "District of Columbia",
    "District Of Columbia": "District of Columbia"
})

df["State_Code"] = df["State"].map(
    state_abbreviations
)

# Check for unmatched state names

unmatched = df.loc[
    df["State_Code"].isna(),
    "State"
]

if not unmatched.empty:
    raise ValueError(
        f"Unmatched state names: {unmatched.tolist()}"
    )

# Check for duplicate state estimates

if df["State_Code"].duplicated().any():
    raise ValueError(
        "Duplicate state-level estimates detected."
    )

# Validate prevalence percentages

if not df["Prevalence"].between(0, 100).all():
    raise ValueError(
        "Invalid prevalence percentages detected."
    )

# ============================================================
# 4. IDENTIFY STATES WITH NO AVAILABLE DATA
# ============================================================

all_states = pd.DataFrame({
    "State": list(state_abbreviations.keys()),
    "State_Code": list(state_abbreviations.values())
})

missing_states = all_states[
    ~all_states["State_Code"].isin(df["State_Code"])
].copy()

print("\n" + "=" * 65)
print("STATE COVERAGE")
print("=" * 65)

print(
    "Number of jurisdictions with data:",
    df["State_Code"].nunique()
)

print("\nStates without available data:")

print(
    missing_states["State"].tolist()
)

if df["State_Code"].nunique() != 48:
    print(
        "WARNING: Expected 48 jurisdictions "
        "(47 states plus DC). Check the extracted results."
    )

# ============================================================
# 5. DISPLAY DESCRIPTIVE STATISTICS
# ============================================================

results = df[
    [
        "State",
        "State_Code",
        "Frequency",
        "Prevalence",
        "Standard_Error",
        "Lower_CI",
        "Upper_CI"
    ]
].sort_values(
    "Prevalence",
    ascending=False
)

print("\n" + "=" * 65)
print("STATE-LEVEL WEIGHTED DEPRESSION PREVALENCE")
print("=" * 65)

print(
    results.round(2).to_string(index=False)
)

print("\nHighest depression prevalence:")

print(
    df.nlargest(5, "Prevalence")[
        ["State", "Prevalence", "Lower_CI", "Upper_CI"]
    ].round(2).to_string(index=False)
)

print("\nLowest depression prevalence:")

print(
    df.nsmallest(5, "Prevalence")[
        ["State", "Prevalence", "Lower_CI", "Upper_CI"]
    ].round(2).to_string(index=False)
)

print(
    f"\nMinimum prevalence: "
    f"{df['Prevalence'].min():.2f}%"
)

print(
    f"Maximum prevalence: "
    f"{df['Prevalence'].max():.2f}%"
)

# ============================================================
# 6. CREATE INTERACTIVE HOVER LABELS
# ============================================================

df["Hover_Text"] = df.apply(
    lambda row: (
        f"<b>{row['State']}</b><br>"
        f"Weighted depression prevalence: "
        f"{row['Prevalence']:.2f}%<br>"
        f"95% CI: {row['Lower_CI']:.2f}%–"
        f"{row['Upper_CI']:.2f}%<br>"
        f"Depression cases (unweighted): "
        f"{row['Frequency']:,.0f}"
    ),
    axis=1
)

# ============================================================
# 7. CREATE UNITED STATES CHOROPLETH MAP
# ============================================================

fig = go.Figure()

# ------------------------------------------------------------
# States without available data: gray
# ------------------------------------------------------------

if not missing_states.empty:

    fig.add_trace(
        go.Choropleth(
            locations=missing_states["State_Code"],
            locationmode="USA-states",
            z=[0] * len(missing_states),

            colorscale=[
                [0, "#D1D5DB"],
                [1, "#D1D5DB"]
            ],

            zmin=0,
            zmax=1,

            showscale=False,

            marker_line_color="white",
            marker_line_width=1.2,

            text=missing_states["State"],

            hovertemplate=(
                "<b>%{text}</b><br>"
                "2025 data unavailable"
                "<extra></extra>"
            ),

            name="Data unavailable"
        )
    )

# ------------------------------------------------------------
# States with available survey-weighted prevalence
# ------------------------------------------------------------

fig.add_trace(
    go.Choropleth(
        locations=df["State_Code"],
        locationmode="USA-states",

        z=df["Prevalence"],

        colorscale="YlOrRd",

        zmin=min(10, df["Prevalence"].min()),
        zmax=max(30, df["Prevalence"].max()),

        marker_line_color="white",
        marker_line_width=1.2,

        text=df["Hover_Text"],

        hovertemplate="%{text}<extra></extra>",

        colorbar=dict(
            title=dict(
                text="Depression<br>prevalence (%)",
                font=dict(size=18)
            ),

            tickvals=[10, 15, 20, 25, 30],
            ticksuffix="%",

            tickfont=dict(size=16),

            thickness=25,
            len=0.70,

            outlinewidth=0,

            x=0.95,
            y=0.50
        ),

        name="Weighted prevalence"
    )
)

# ============================================================
# 8. FORMAT MAP FOR CAPSTONE PRESENTATION
# ============================================================

missing_label = (
    ", ".join(missing_states["State"])
    if not missing_states.empty
    else "None"
)

fig.update_layout(

    title=dict(
        text=(
            "<b>Geographic Distribution of Diagnosed Depression</b>"
            "<br><sup>"
            "Survey-weighted prevalence among U.S. adults "
            "| 2025 BRFSS"
            "</sup>"
        ),

        x=0.5,
        xanchor="center",

        font=dict(
            family="Arial",
            size=30,
            color="#173D5D"
        )
    ),

    geo=dict(
        scope="usa",
        projection_type="albers usa",

        showland=True,
        landcolor="#D1D5DB",

        showlakes=True,
        lakecolor="white",

        showsubunits=True,
        subunitcolor="white",

        bgcolor="white"
    ),

    font=dict(
        family="Arial",
        color="#173D5D",
        size=16
    ),

    paper_bgcolor="white",
    plot_bgcolor="white",

    width=1600,
    height=900,

    margin=dict(
        l=35,
        r=100,
        t=125,
        b=110
    ),

    annotations=[
        dict(
            x=0,
            y=-0.06,

            xref="paper",
            yref="paper",

            text=(
                "Source: 2025 BRFSS | "
                "Survey-weighted prevalence of lifetime diagnosed depression"
                "<br>"
                f"Gray: Data unavailable ({missing_label})."
            ),

            showarrow=False,
            xanchor="left",
            align="left",

            font=dict(
                size=16,
                color="#555555"
            )
        )
    ]
)

# ============================================================
# 9. EXPORT INTERACTIVE HTML MAP
# ============================================================

html_path = (
    output_dir /
    "BRFSS2025_Weighted_Depression_US_Map.html"
)

fig.write_html(str(html_path))

print(
    f"\nInteractive HTML map saved:\n{html_path}"
)

# ============================================================
# 10. EXPORT HIGH-RESOLUTION PNG
# ============================================================

png_path = (
    output_dir /
    "BRFSS2025_Weighted_Depression_US_Map.png"
)

try:

    fig.write_image(
        str(png_path),
        width=1600,
        height=900,
        scale=3
    )

    print(
        f"\nHigh-resolution PNG saved:\n{png_path}"
    )

except Exception as e:

    print("\nPNG export could not be completed.")
    print(e)

    print(
        "\nEnsure Kaleido and Google Chrome are installed."
    )

# ============================================================
# 11. EXPORT STATE-LEVEL DESCRIPTIVE STATISTICS
# ============================================================

csv_path = (
    output_dir /
    "BRFSS2025_State_Weighted_Depression_Results.csv"
)

results.to_csv(
    csv_path,
    index=False
)

print(
    f"\nState-level statistics saved:\n{csv_path}"
)

# ============================================================
# 12. DISPLAY INTERACTIVE MAP
# ============================================================

fig.show(renderer="browser")

print("\n" + "=" * 65)
print("ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 65)