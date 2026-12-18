# BRFSS 2025 Depression Analysis

Python workflows for building a BRFSS analytical cohort, comparing depression-classification models and class-imbalance methods, interpreting model features, and creating supporting visualizations.

## Project layout

```text
BRFSS 2025/
├── BRFSS2025_AllStates_Analytical_File.xlsx
├── BRFSS2025_AllStates_Descriptives (3).xlsx
├── README.md
├── BRFSS Cohort Builder/
│   ├── brfss_baseline.py
│   ├── brfss_sensitivity.py
│   └── brfss_common.py
├── Class Balance Methods/
│   ├── class_weighting.py
│   ├── random_oversampling.py
│   └── smote_sensitivity.py
├── Feature Importance/
│   ├── feature_importance.py
│   └── ClassWeighted_GradientBoosting_FeatureImportance.py
└── Miscellaneous/
    ├── gismap_depression.py
    └── missingdatachart.py
```

`brfss_common.py` provides shared data cleaning, one-hot encoding, and the analytical-workbook path used by the modeling scripts.

The intended GitHub contents are these four folders, both input workbooks, and this README. Locally generated workbooks, plots, maps, Python bytecode, and Excel lock files are not required to run the project.

## Input data

The cohort and modeling scripts expect this Excel workbook in the project root:

```text
BRFSS2025_AllStates_Analytical_File.xlsx
```

The workbook must contain an `Analytical_Data` worksheet. Commit `BRFSS2025_AllStates_Analytical_File.xlsx` at the project root so the modeling scripts can find it. The helper resolves its location relative to the project, rather than a user-specific absolute path. Before publishing, verify that the workbook contains no direct identifiers and that you are permitted to redistribute it.

The GIS script uses the state-level descriptive workbook `BRFSS2025_AllStates_Descriptives (3).xlsx` in the project root and expects a `Dep_State_Weighted` worksheet. This workbook is included as a separate project input. Its PNG export may also require Google Chrome in addition to Plotly and Kaleido.

Do not commit Excel lock files (filenames beginning with `~$`). Generated outputs are optional and can be omitted unless you want to publish them.

## Setup

Python 3.10 or later is recommended. From the project root, create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the libraries used by the workflows:

```powershell
python -m pip install numpy pandas matplotlib scikit-learn imbalanced-learn openpyxl shap plotly kaleido
```

## Running the analyses

Run commands from the project root. The shared helper is in `BRFSS Cohort Builder`, so add that folder to `PYTHONPATH` for the current PowerShell session:

```powershell
$env:PYTHONPATH = (Resolve-Path ".\BRFSS Cohort Builder").Path
```

Recommended order for the analyses that compare saved results:

```powershell
python ".\BRFSS Cohort Builder\brfss_baseline.py"
python ".\BRFSS Cohort Builder\brfss_sensitivity.py"
python ".\Class Balance Methods\class_weighting.py"
python ".\Class Balance Methods\smote_sensitivity.py"
python ".\Class Balance Methods\random_oversampling.py"
```

The feature-importance scripts can be run independently after placing the analytical workbook in the project root:

```powershell
python ".\Feature Importance\feature_importance.py"
python ".\Feature Importance\ClassWeighted_GradientBoosting_FeatureImportance.py"
```

The missing-data chart uses embedded summary values and can be run independently. The GIS map requires the separate workbook described above:

```powershell
python ".\Miscellaneous\missingdatachart.py"
python ".\Miscellaneous\gismap_depression.py"
```

The class-balance workflows use the same five-fold stratified cross-validation settings and are intended to compare:

- Class weighting
- SMOTENC oversampling
- Random oversampling

Run the preceding cohort analyses first because later scripts may read their Excel results when assembling comparisons. Each script prints its output locations when it completes.

## Outputs

The modeling scripts write Excel result workbooks and ROC or feature-importance plots next to the analytical input workbook. The class-weighted feature-importance script also creates a `ClassWeighted_GradientBoosting_Interpretation` output folder. The GIS script writes an interactive HTML map and a PNG beside its input workbook. The missing-data chart saves its PNG files in the user's Downloads folder.

## Reproducibility

The modeling scripts use a fixed random seed (`2026`) and five-fold stratified cross-validation. They report metrics including sensitivity, false-negative rate, specificity, precision, F1, accuracy, balanced accuracy, AUC, and high-sensitivity partial AUC; individual scripts may report a subset or additional analysis-specific results.
