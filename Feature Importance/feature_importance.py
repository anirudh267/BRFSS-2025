# ======================================================================
# BRFSS 2025 CAPSTONE
# GRADIENT BOOSTING:
# FEATURE IMPORTANCE + FEATURE ASSOCIATION MATRIX
#
# Uses same baseline framework as model comparison:
#   - Complete cases only
#   - No imputation
#   - No class-imbalance correction
#   - 5-fold stratified cross-validation
#
# Feature importance:
#   Permutation importance based on held-out validation AUC
#
# Feature association matrix:
#   Categorical vs categorical = Cramer's V
#   Categorical vs numeric     = Correlation ratio (eta)
#   Numeric vs numeric         = Absolute Pearson correlation
#
# Outputs:
#   1. GradientBoosting_Feature_Importance.xlsx
#   2. GradientBoosting_Feature_Importance.png
#   3. Feature_Association_Matrix.png
# ======================================================================


# ======================================================================
# 1. IMPORT PACKAGES
# ======================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from brfss_common import (
    ANALYTICAL_FILE_PATH as file_path,
    clean_depression,
)

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.pipeline import Pipeline

from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    roc_auc_score
)

from sklearn.metrics.cluster import contingency_matrix


# ======================================================================
# 2. SETTINGS
# ======================================================================

RANDOM_SEED = 2026

N_FOLDS = 5

# Number of permutation repeats per fold
PERMUTATION_REPEATS = 5

# Number of features shown in importance plot
TOP_N_IMPORTANCE = 20

# Number of top features shown in association heatmap
TOP_N_ASSOCIATION = 15


# ======================================================================
# 3. FILE PATHS
# ======================================================================

output_excel = (
    file_path.parent
    / "GradientBoosting_Feature_Importance.xlsx"
)


importance_plot_path = (
    file_path.parent
    / "GradientBoosting_Feature_Importance.png"
)


association_plot_path = (
    file_path.parent
    / "Feature_Association_Matrix.png"
)


# ======================================================================
# 4. READ DATA
# ======================================================================

print("\nReading BRFSS analytical file...")


brfss = pd.read_excel(
    file_path,
    sheet_name="Analytical_Data"
)


print(
    "\nOriginal dimensions:",
    brfss.shape
)


# ======================================================================
# 5. CLEAN DEPRESSION OUTCOME
# ======================================================================

brfss["depression"] = (

    brfss["depression"]

    .apply(
        clean_depression
    )

)


brfss = (

    brfss

    .loc[
        brfss["depression"].notna()
    ]

    .copy()

)


brfss["depression"] = (

    brfss["depression"]

    .astype(int)

)


# ======================================================================
# 6. DEFINE PREDICTORS
#
# Same predictors used in baseline model comparison.
# ======================================================================

predictors = [

    # Geography
    "state_name",
    "urban_rural",

    # Demographics
    "race_eth",
    "age_group",
    "sex",
    "marital_status",
    "veteran",

    # Socioeconomic
    "education",
    "income",
    "employment",
    "housing",
    "children_cat",

    # Healthcare access
    "insured",
    "insurance_source",
    "personal_provider",
    "cost_barrier",
    "routine_checkup",

    # Health behaviors
    "smoking_status",
    "current_ecig",
    "binge_drinking",
    "heavy_drinking",
    "physically_active",
    "sleep_hours",
    "bmi_category",

    # General health
    "general_health",
    "physical_health_days",

    # Chronic conditions
    "diabetes_status",
    "copd",
    "stroke",
    "arthritis",
    "heart_attack",
    "coronary_hd",
    "asthma",
    "kidney_disease",

    # Disability
    "hearing_difficulty",
    "vision_difficulty",
    "cognitive_difficulty",
    "walking_difficulty",
    "selfcare_difficulty",
    "independent_difficulty"
]


# ======================================================================
# 7. CHECK VARIABLES
# ======================================================================

missing_variables = [

    variable

    for variable in predictors

    if variable not in brfss.columns

]


if missing_variables:

    raise ValueError(

        "Missing variables: "

        + ", ".join(
            missing_variables
        )

    )


# ======================================================================
# 8. NUMERIC AND CATEGORICAL VARIABLES
# ======================================================================

numeric_predictors = [

    "sleep_hours",

    "physical_health_days"

]


categorical_predictors = [

    variable

    for variable in predictors

    if variable not in numeric_predictors

]


# ======================================================================
# 9. CREATE MODEL DATA
# ======================================================================

model_data = brfss[

    ["depression"]

    + predictors

].copy()


# ======================================================================
# 10. CLEAN CATEGORICAL VARIABLES
# ======================================================================

missing_strings = [

    "",
    ".",
    "NA",
    "N/A",
    "NULL",
    "nan",
    "<NA>"

]


for variable in categorical_predictors:

    model_data[variable] = (

        model_data[variable]

        .astype("string")

        .str.strip()

    )


    model_data[variable] = (

        model_data[variable]

        .replace(

            missing_strings,

            pd.NA

        )

    )


# ======================================================================
# 11. CLEAN NUMERIC VARIABLES
# ======================================================================

for variable in numeric_predictors:

    model_data[variable] = (

        pd.to_numeric(

            model_data[variable],

            errors="coerce"

        )

    )


# ======================================================================
# 12. COMPLETE-CASE SAMPLE
#
# Same baseline complete-case approach.
# ======================================================================

n_original = len(
    model_data
)


complete_data = (

    model_data

    .dropna(

        subset=[
            "depression"
        ]
        + predictors

    )

    .copy()

    .reset_index(
        drop=True
    )

)


n_complete = len(
    complete_data
)


print(
    "\n============================================================"
)

print(
    "COMPLETE-CASE SAMPLE"
)

print(
    "============================================================"
)


print(
    f"Original N: {n_original:,}"
)


print(
    f"Complete-case N: {n_complete:,}"
)


print(
    f"Excluded: {n_original - n_complete:,}"
)


print(
    f"Percent retained: "
    f"{100 * n_complete / n_original:.2f}%"
)


# ======================================================================
# 13. DEFINE X AND Y
# ======================================================================

X = (

    complete_data[

        predictors

    ]

    .copy()

)


y = (

    complete_data[

        "depression"

    ]

    .astype(int)

)


# ======================================================================
# 14. ORDINAL ENCODER FOR GRADIENT BOOSTING
#
# Same strategy used in baseline model.
# ======================================================================

ordinal_encoder = OrdinalEncoder(

    handle_unknown="use_encoded_value",

    unknown_value=-1,

    dtype=np.float32

)


preprocessor = ColumnTransformer(

    transformers=[

        (

            "categorical",

            ordinal_encoder,

            categorical_predictors

        ),

        (

            "numeric",

            "passthrough",

            numeric_predictors

        )

    ],

    remainder="drop"

)


# Categorical variables appear first after transformation

categorical_indices = list(

    range(

        len(
            categorical_predictors
        )

    )

)


# ======================================================================
# 15. GRADIENT BOOSTING MODEL
#
# Same settings as baseline analysis.
# ======================================================================

gradient_boosting_model = Pipeline(

    steps=[

        (

            "preprocess",

            preprocessor

        ),

        (

            "model",

            HistGradientBoostingClassifier(

                learning_rate=0.05,

                max_iter=200,

                max_leaf_nodes=15,

                categorical_features=
                    categorical_indices,

                random_state=
                    RANDOM_SEED

            )

        )

    ]

)


# ======================================================================
# 16. CREATE SAME 5 CROSS-VALIDATION FOLDS
# ======================================================================

cv = StratifiedKFold(

    n_splits=N_FOLDS,

    shuffle=True,

    random_state=
        RANDOM_SEED

)


folds = list(

    cv.split(

        X,

        y

    )

)


# ======================================================================
# 17. RUN GRADIENT BOOSTING + PERMUTATION IMPORTANCE
#
# Importance is measured on the HELD-OUT validation fold.
#
# Larger decrease in AUC after shuffling =
# more important predictor.
# ======================================================================

fold_importance_results = []

oof_probability = np.full(

    len(X),

    np.nan

)


fold_auc_results = []


print(
    "\n============================================================"
)

print(
    "5-FOLD GRADIENT BOOSTING PERMUTATION IMPORTANCE"
)

print(
    "============================================================"
)


for fold_number, (

    train_index,

    validation_index

) in enumerate(

    folds,

    start=1

):


    print(
        f"\nFold {fold_number}/{N_FOLDS}"
    )


    X_train = X.iloc[
        train_index
    ]


    X_validation = X.iloc[
        validation_index
    ]


    y_train = y.iloc[
        train_index
    ]


    y_validation = y.iloc[
        validation_index
    ]


    # --------------------------------------------------------------
    # Fit fresh gradient boosting model
    # --------------------------------------------------------------

    model = clone(

        gradient_boosting_model

    )


    model.fit(

        X_train,

        y_train

    )


    # --------------------------------------------------------------
    # Validation probabilities
    # --------------------------------------------------------------

    probability = (

        model

        .predict_proba(

            X_validation

        )

        [:, 1]

    )


    oof_probability[

        validation_index

    ] = probability


    # --------------------------------------------------------------
    # Fold AUC
    # --------------------------------------------------------------

    fold_auc = roc_auc_score(

        y_validation,

        probability

    )


    fold_auc_results.append({

        "Fold":
            fold_number,

        "AUC":
            fold_auc

    })


    print(
        f"Validation AUC: "
        f"{fold_auc:.4f}"
    )


    # --------------------------------------------------------------
    # PERMUTATION IMPORTANCE
    #
    # Because estimator = full Pipeline,
    # importance corresponds to ORIGINAL predictors,
    # not dummy/encoded columns.
    # --------------------------------------------------------------

    print(
        "Calculating permutation importance..."
    )


    importance = permutation_importance(

        model,

        X_validation,

        y_validation,

        scoring="roc_auc",

        n_repeats=
            PERMUTATION_REPEATS,

        random_state=
            RANDOM_SEED
            + fold_number,

        n_jobs=-1

    )


    # --------------------------------------------------------------
    # Save importance for each feature
    # --------------------------------------------------------------

    fold_table = pd.DataFrame({

        "Feature":
            predictors,

        "Importance_Mean":
            importance.importances_mean,

        "Importance_SD":
            importance.importances_std,

        "Fold":
            fold_number

    })


    fold_importance_results.append(

        fold_table

    )


# ======================================================================
# 18. COMBINE FOLD IMPORTANCE RESULTS
# ======================================================================

fold_importance_results = pd.concat(

    fold_importance_results,

    ignore_index=True

)


# ======================================================================
# 19. AVERAGE IMPORTANCE ACROSS 5 FOLDS
# ======================================================================

feature_importance = (

    fold_importance_results

    .groupby(

        "Feature",

        as_index=False

    )

    .agg(

        Mean_Importance=(

            "Importance_Mean",

            "mean"

        ),

        SD_Across_Folds=(

            "Importance_Mean",

            "std"

        ),

        Min_Importance=(

            "Importance_Mean",

            "min"

        ),

        Max_Importance=(

            "Importance_Mean",

            "max"

        )

    )

)


feature_importance = (

    feature_importance

    .sort_values(

        "Mean_Importance",

        ascending=False

    )

    .reset_index(
        drop=True
    )

)


feature_importance["Rank"] = (

    np.arange(

        1,

        len(
            feature_importance
        )
        + 1

    )

)


feature_importance = feature_importance[

    [

        "Rank",

        "Feature",

        "Mean_Importance",

        "SD_Across_Folds",

        "Min_Importance",

        "Max_Importance"

    ]

]


print(
    "\n============================================================"
)

print(
    "FEATURE IMPORTANCE"
)

print(
    "============================================================"
)


print(

    feature_importance

    .round(5)

    .to_string(
        index=False
    )

)


# ======================================================================
# 20. POOLED OUT-OF-FOLD AUC
# ======================================================================

pooled_auc = roc_auc_score(

    y,

    oof_probability

)


print(
    "\nPooled out-of-fold AUC:"
)

print(
    round(
        pooled_auc,
        4
    )
)


# ======================================================================
# 21. FEATURE IMPORTANCE HORIZONTAL BAR PLOT
#
# Show top 20 predictors.
# ======================================================================

plot_importance = (

    feature_importance

    .head(
        TOP_N_IMPORTANCE
    )

    .sort_values(

        "Mean_Importance",

        ascending=True

    )

)


plt.figure(

    figsize=(

        10,

        8

    )

)


plt.barh(

    plot_importance[
        "Feature"
    ],

    plot_importance[
        "Mean_Importance"
    ],

    xerr=

        plot_importance[
            "SD_Across_Folds"
        ],

    capsize=3

)


plt.xlabel(

    "Mean Decrease in Validation AUC After Permutation"

)


plt.ylabel(

    "Predictor"

)


plt.title(

    "Gradient Boosting Feature Importance\n"
    "5-Fold Cross-Validated Permutation Importance"

)


plt.tight_layout()


plt.savefig(

    importance_plot_path,

    dpi=300,

    bbox_inches="tight"

)


plt.show()


# ======================================================================
# 22. MIXED FEATURE ASSOCIATION FUNCTIONS
#
# Because most BRFSS predictors are categorical,
# Pearson correlation for all variables would be inappropriate.
#
# We therefore use:
#
# categorical + categorical:
#     Cramer's V
#
# categorical + numeric:
#     Correlation ratio (eta)
#
# numeric + numeric:
#     Absolute Pearson correlation
#
# All values range from 0 to 1.
# ======================================================================


# ----------------------------------------------------------------------
# Cramer's V
# ----------------------------------------------------------------------

def cramers_v(

    x,

    y

):

    x_codes = pd.factorize(
        x
    )[0]


    y_codes = pd.factorize(
        y
    )[0]


    table = contingency_matrix(

        x_codes,

        y_codes

    )


    n = table.sum()


    if n == 0:

        return np.nan


    row_totals = (

        table.sum(
            axis=1,
            keepdims=True
        )

    )


    column_totals = (

        table.sum(
            axis=0,
            keepdims=True
        )

    )


    expected = (

        row_totals

        @ column_totals

        / n

    )


    valid = expected > 0


    chi_square = (

        (
            (
                table[valid]
                - expected[valid]
            )
            ** 2
        )

        / expected[valid]

    ).sum()


    rows, columns = (
        table.shape
    )


    denominator = min(

        rows - 1,

        columns - 1

    )


    if denominator <= 0:

        return 0.0


    return np.sqrt(

        (
            chi_square
            / n
        )

        / denominator

    )


# ----------------------------------------------------------------------
# Correlation ratio
# ----------------------------------------------------------------------

def correlation_ratio(

    categories,

    numeric

):

    codes = pd.factorize(

        categories

    )[0]


    numeric = np.asarray(

        numeric,

        dtype=float

    )


    valid = (

        (codes >= 0)

        &

        np.isfinite(
            numeric
        )

    )


    codes = codes[
        valid
    ]


    numeric = numeric[
        valid
    ]


    if len(
        numeric
    ) == 0:

        return np.nan


    total_mean = (

        numeric.mean()

    )


    total_ss = (

        (
            numeric
            - total_mean
        )
        ** 2

    ).sum()


    if total_ss == 0:

        return 0.0


    group_counts = np.bincount(

        codes

    )


    group_sums = np.bincount(

        codes,

        weights=numeric

    )


    nonzero = (

        group_counts
        > 0

    )


    group_means = np.zeros(

        len(
            group_counts
        )

    )


    group_means[

        nonzero

    ] = (

        group_sums[
            nonzero
        ]

        /

        group_counts[
            nonzero
        ]

    )


    between_ss = (

        group_counts[
            nonzero
        ]

        *

        (
            group_means[
                nonzero
            ]

            - total_mean
        )
        ** 2

    ).sum()


    eta_squared = (

        between_ss

        / total_ss

    )


    return np.sqrt(

        max(

            eta_squared,

            0

        )

    )


# ======================================================================
# 23. FUNCTION TO CALCULATE ASSOCIATION BETWEEN TWO FEATURES
# ======================================================================

def feature_association(

    data,

    feature1,

    feature2

):

    feature1_numeric = (

        feature1
        in numeric_predictors

    )


    feature2_numeric = (

        feature2
        in numeric_predictors

    )


    # --------------------------------------------------------------
    # Numeric vs numeric
    # --------------------------------------------------------------

    if (

        feature1_numeric

        and

        feature2_numeric

    ):

        correlation = (

            data[

                [
                    feature1,
                    feature2
                ]

            ]

            .corr(
                method="pearson"
            )

            .iloc[
                0,
                1
            ]

        )


        return abs(
            correlation
        )


    # --------------------------------------------------------------
    # Categorical vs categorical
    # --------------------------------------------------------------

    elif (

        not feature1_numeric

        and

        not feature2_numeric

    ):

        return cramers_v(

            data[
                feature1
            ],

            data[
                feature2
            ]

        )


    # --------------------------------------------------------------
    # Categorical vs numeric
    # --------------------------------------------------------------

    elif (

        not feature1_numeric

        and

        feature2_numeric

    ):

        return correlation_ratio(

            data[
                feature1
            ],

            data[
                feature2
            ]

        )


    else:

        return correlation_ratio(

            data[
                feature2
            ],

            data[
                feature1
            ]

        )


# ======================================================================
# 24. CALCULATE FULL FEATURE ASSOCIATION MATRIX
# ======================================================================

print(
    "\n============================================================"
)

print(
    "CALCULATING FEATURE ASSOCIATION MATRIX"
)

print(
    "============================================================"
)


association_matrix = pd.DataFrame(

    np.eye(
        len(
            predictors
        )
    ),

    index=predictors,

    columns=predictors

)


for i, feature1 in enumerate(

    predictors

):


    print(

        f"Feature "
        f"{i + 1}/"
        f"{len(predictors)}: "
        f"{feature1}"

    )


    for j in range(

        i + 1,

        len(
            predictors
        )

    ):


        feature2 = predictors[
            j
        ]


        association = (

            feature_association(

                complete_data,

                feature1,

                feature2

            )

        )


        association_matrix.loc[

            feature1,

            feature2

        ] = association


        association_matrix.loc[

            feature2,

            feature1

        ] = association


# ======================================================================
# 25. ASSOCIATION MATRIX FOR TOP IMPORTANT FEATURES
#
# Full 38-feature matrix is exported to Excel.
#
# For readability, plot only top 15 important features.
# ======================================================================

top_features = (

    feature_importance

    .head(
        TOP_N_ASSOCIATION
    )

    ["Feature"]

    .tolist()

)


plot_matrix = association_matrix.loc[

    top_features,

    top_features

]


# ======================================================================
# 26. PLOT FEATURE ASSOCIATION MATRIX
# ======================================================================

fig, ax = plt.subplots(

    figsize=(

        12,

        10

    )

)


image = ax.imshow(

    plot_matrix,

    vmin=0,

    vmax=1,

    aspect="auto"

)


ax.set_xticks(

    np.arange(
        len(
            top_features
        )
    )

)


ax.set_yticks(

    np.arange(
        len(
            top_features
        )
    )

)


ax.set_xticklabels(

    top_features,

    rotation=90

)


ax.set_yticklabels(

    top_features

)


# Add association values to cells

for i in range(

    len(
        top_features
    )

):


    for j in range(

        len(
            top_features
        )

    ):


        value = (

            plot_matrix.iloc[
                i,
                j
            ]

        )


        ax.text(

            j,

            i,

            f"{value:.2f}",

            ha="center",

            va="center",

            fontsize=7

        )


colorbar = fig.colorbar(

    image,

    ax=ax

)


colorbar.set_label(

    "Association Strength"

)


ax.set_title(

    "Feature Association Matrix\n"
    "Top Gradient Boosting Predictors"

)


plt.tight_layout()


plt.savefig(

    association_plot_path,

    dpi=300,

    bbox_inches="tight"

)


plt.show()


# ======================================================================
# 27. IDENTIFY STRONGLY ASSOCIATED FEATURE PAIRS
#
# Optional useful table.
# ======================================================================

association_pairs = []


for i in range(

    len(
        predictors
    )

):


    for j in range(

        i + 1,

        len(
            predictors
        )

    ):


        association_pairs.append({

            "Feature_1":
                predictors[i],

            "Feature_2":
                predictors[j],

            "Association":
                association_matrix.iloc[
                    i,
                    j
                ]

        })


association_pairs = pd.DataFrame(

    association_pairs

)


association_pairs = (

    association_pairs

    .sort_values(

        "Association",

        ascending=False

    )

    .reset_index(
        drop=True
    )

)


print(
    "\nStrongest predictor associations:"
)


print(

    association_pairs

    .head(20)

    .round(3)

    .to_string(
        index=False
    )

)


# ======================================================================
# 28. FOLD AUC TABLE
# ======================================================================

fold_auc_results = pd.DataFrame(

    fold_auc_results

)


# ======================================================================
# 29. SAVE RESULTS TO EXCEL
# ======================================================================

with pd.ExcelWriter(

    output_excel,

    engine="openpyxl"

) as writer:


    # Main feature importance ranking

    feature_importance.to_excel(

        writer,

        sheet_name=
            "Feature_Importance",

        index=False

    )


    # Fold-specific feature importance

    fold_importance_results.to_excel(

        writer,

        sheet_name=
            "Fold_Importance",

        index=False

    )


    # Fold AUC

    fold_auc_results.to_excel(

        writer,

        sheet_name=
            "Fold_AUC",

        index=False

    )


    # Full feature association matrix

    association_matrix.to_excel(

        writer,

        sheet_name=
            "Association_Matrix"

    )


    # Ranked association pairs

    association_pairs.to_excel(

        writer,

        sheet_name=
            "Association_Pairs",

        index=False

    )


# ======================================================================
# 30. FINAL OUTPUT
# ======================================================================

print(
    "\n============================================================"
)

print(
    "ANALYSIS COMPLETE"
)

print(
    "============================================================"
)


print(
    "\nTop 10 most important features:"
)


print(

    feature_importance

    .head(10)

    [
        [
            "Rank",
            "Feature",
            "Mean_Importance",
            "SD_Across_Folds"
        ]
    ]

    .round(5)

    .to_string(
        index=False
    )

)


print(
    "\nPooled OOF AUC:"
)

print(
    round(
        pooled_auc,
        4
    )
)


print(
    "\nExcel results saved to:"
)

print(
    output_excel
)


print(
    "\nFeature importance plot saved to:"
)

print(
    importance_plot_path
)


print(
    "\nFeature association matrix saved to:"
)

print(
    association_plot_path
)


# ======================================================================
# BRFSS 2025 CAPSTONE
# SHAP ANALYSIS FOR GRADIENT BOOSTING MODEL
#
# Model:
#   HistGradientBoostingClassifier
#
# Baseline setup:
#   - Complete cases only
#   - No imputation
#   - No class-imbalance correction
#   - Same predictors and model specification used in baseline analysis
#
# Outputs:
#   1. GradientBoosting_SHAP_Beeswarm.png
#   2. GradientBoosting_SHAP_Bar.png
#   3. GradientBoosting_SHAP_Importance.xlsx
#
# Install SHAP once if needed:
#
# pip install shap
# ======================================================================


# ======================================================================
# 1. IMPORT PACKAGES
# ======================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap



from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier


# ======================================================================
# 2. SETTINGS
# ======================================================================

RANDOM_SEED = 2026

# Number of observations used for SHAP plots.
#
# 5,000 is usually plenty for a stable global SHAP summary
# and is much faster than explaining all ~200,000 respondents.

SHAP_SAMPLE_SIZE = 5000

TOP_N_FEATURES = 20


# ======================================================================
# 3. FILE PATHS
# ======================================================================

shap_beeswarm_path = (
    file_path.parent
    / "GradientBoosting_SHAP_Beeswarm.png"
)


shap_bar_path = (
    file_path.parent
    / "GradientBoosting_SHAP_Bar.png"
)


shap_excel_path = (
    file_path.parent
    / "GradientBoosting_SHAP_Importance.xlsx"
)


# ======================================================================
# 4. READ DATA
# ======================================================================

print("\nReading BRFSS analytical file...")


brfss = pd.read_excel(
    file_path,
    sheet_name="Analytical_Data"
)


print(
    "\nOriginal dimensions:",
    brfss.shape
)


# ======================================================================
# 5. CLEAN DEPRESSION OUTCOME
# ======================================================================

brfss["depression"] = (

    brfss["depression"]

    .apply(
        clean_depression
    )

)


brfss = (

    brfss

    .loc[
        brfss["depression"].notna()
    ]

    .copy()

)


brfss["depression"] = (

    brfss["depression"]

    .astype(int)

)


# ======================================================================
# 6. DEFINE PREDICTORS
#
# Same predictor set used in baseline model comparison.
# ======================================================================

predictors = [

    # Geography
    "state_name",
    "urban_rural",

    # Demographics
    "race_eth",
    "age_group",
    "sex",
    "marital_status",
    "veteran",

    # Socioeconomic
    "education",
    "income",
    "employment",
    "housing",
    "children_cat",

    # Healthcare access
    "insured",
    "insurance_source",
    "personal_provider",
    "cost_barrier",
    "routine_checkup",

    # Health behaviors
    "smoking_status",
    "current_ecig",
    "binge_drinking",
    "heavy_drinking",
    "physically_active",
    "sleep_hours",
    "bmi_category",

    # General health
    "general_health",
    "physical_health_days",

    # Chronic conditions
    "diabetes_status",
    "copd",
    "stroke",
    "arthritis",
    "heart_attack",
    "coronary_hd",
    "asthma",
    "kidney_disease",

    # Disability
    "hearing_difficulty",
    "vision_difficulty",
    "cognitive_difficulty",
    "walking_difficulty",
    "selfcare_difficulty",
    "independent_difficulty"
]


# ======================================================================
# 7. DEFINE NUMERIC AND CATEGORICAL PREDICTORS
# ======================================================================

numeric_predictors = [

    "sleep_hours",

    "physical_health_days"

]


categorical_predictors = [

    variable

    for variable in predictors

    if variable not in numeric_predictors

]


# ======================================================================
# 8. CREATE MODEL DATA
# ======================================================================

model_data = brfss[

    ["depression"]

    + predictors

].copy()


# ======================================================================
# 9. CLEAN CATEGORICAL VARIABLES
#
# NO imputation.
# ======================================================================

missing_strings = [

    "",
    ".",
    "NA",
    "N/A",
    "NULL",
    "nan",
    "<NA>"

]


for variable in categorical_predictors:

    model_data[variable] = (

        model_data[variable]

        .astype("string")

        .str.strip()

    )


    model_data[variable] = (

        model_data[variable]

        .replace(

            missing_strings,

            pd.NA

        )

    )


# ======================================================================
# 10. CLEAN NUMERIC VARIABLES
# ======================================================================

for variable in numeric_predictors:

    model_data[variable] = (

        pd.to_numeric(

            model_data[variable],

            errors="coerce"

        )

    )


# ======================================================================
# 11. COMPLETE-CASE SAMPLE
#
# Same baseline complete-case restriction.
# ======================================================================

complete_data = (

    model_data

    .dropna(

        subset=[
            "depression"
        ]
        + predictors

    )

    .copy()

    .reset_index(
        drop=True
    )

)


print(
    "\nComplete-case N:",
    f"{len(complete_data):,}"
)


# ======================================================================
# 12. DEFINE X AND Y
# ======================================================================

X = (

    complete_data[
        predictors
    ]

    .copy()

)


y = (

    complete_data[
        "depression"
    ]

    .astype(int)

)


# ======================================================================
# 13. ORDINAL ENCODER
#
# Same encoding approach used for HistGradientBoosting model.
#
# Important:
# Each original predictor remains ONE model feature.
# This makes the SHAP output correspond directly to variables such as:
#
# general_health
# age_group
# cognitive_difficulty
# etc.
# ======================================================================

ordinal_encoder = OrdinalEncoder(

    handle_unknown="use_encoded_value",

    unknown_value=-1,

    dtype=np.float32

)


preprocessor = ColumnTransformer(

    transformers=[

        (

            "categorical",

            ordinal_encoder,

            categorical_predictors

        ),

        (

            "numeric",

            "passthrough",

            numeric_predictors

        )

    ],

    remainder="drop"

)


# ======================================================================
# 14. CATEGORICAL FEATURE LOCATIONS
#
# After transformation:
#
# categorical predictors appear first,
# followed by numeric predictors.
# ======================================================================

categorical_indices = list(

    range(
        len(
            categorical_predictors
        )
    )

)


# ======================================================================
# 15. DEFINE GRADIENT BOOSTING MODEL
#
# Same specification used in your baseline analysis.
# ======================================================================

gradient_boosting_model = Pipeline(

    steps=[

        (

            "preprocess",

            preprocessor

        ),

        (

            "model",

            HistGradientBoostingClassifier(

                learning_rate=0.05,

                max_iter=200,

                max_leaf_nodes=15,

                categorical_features=
                    categorical_indices,

                random_state=
                    RANDOM_SEED

            )

        )

    ]

)


# ======================================================================
# 16. FIT FINAL GRADIENT BOOSTING MODEL
#
# Since gradient boosting was selected after cross-validation,
# refit the same model using the entire complete-case dataset
# for final interpretation.
# ======================================================================

print(
    "\nFitting final Gradient Boosting model..."
)


gradient_boosting_model.fit(

    X,

    y

)


print(
    "Model fitting complete."
)


# ======================================================================
# 17. EXTRACT FITTED PREPROCESSOR AND MODEL
# ======================================================================

fitted_preprocessor = (

    gradient_boosting_model

    .named_steps[
        "preprocess"
    ]

)


fitted_model = (

    gradient_boosting_model

    .named_steps[
        "model"
    ]

)


# ======================================================================
# 18. TRANSFORM ALL DATA
# ======================================================================

X_encoded = (

    fitted_preprocessor

    .transform(
        X
    )

)


X_encoded = np.asarray(

    X_encoded,

    dtype=np.float32

)


# ======================================================================
# 19. FEATURE NAMES IN TRANSFORMED DATA
#
# Order after ColumnTransformer:
#
# categorical predictors
# numeric predictors
# ======================================================================

encoded_feature_names = (

    categorical_predictors

    + numeric_predictors

)


print(
    "\nNumber of transformed predictors:",
    len(encoded_feature_names)
)


print(
    "Encoded matrix shape:",
    X_encoded.shape
)


# ======================================================================
# 20. RANDOM SAMPLE FOR SHAP ANALYSIS
#
# Avoid calculating SHAP values for >200,000 respondents.
#
# Sample is only for model interpretation.
# Model itself was fitted on ALL complete cases.
# ======================================================================

rng = np.random.default_rng(

    RANDOM_SEED

)


sample_size = min(

    SHAP_SAMPLE_SIZE,

    len(
        X_encoded
    )

)


sample_indices = rng.choice(

    len(
        X_encoded
    ),

    size=sample_size,

    replace=False

)


X_shap_array = (

    X_encoded[
        sample_indices
    ]

)


# Convert to DataFrame so SHAP plots show useful predictor names

X_shap = pd.DataFrame(

    X_shap_array,

    columns=
        encoded_feature_names

)


print(
    "\nSHAP sample size:",
    f"{len(X_shap):,}"
)


# ======================================================================
# 21. CREATE SHAP TREE EXPLAINER
#
# TreeExplainer is designed for tree-based ensemble models.
#
# tree_path_dependent does not require a separate background dataset.
# ======================================================================

print(
    "\nCreating SHAP TreeExplainer..."
)


explainer = shap.TreeExplainer(

    fitted_model,

    feature_perturbation=
        "tree_path_dependent"

)


# ======================================================================
# 22. CALCULATE SHAP VALUES
# ======================================================================

print(
    "Calculating SHAP values..."
)


shap_values = explainer(

    X_shap

)


print(
    "SHAP calculations complete."
)


print(
    "\nSHAP values shape:",
    shap_values.values.shape
)


# ======================================================================
# 23. HANDLE POSSIBLE MULTI-OUTPUT SHAP FORMAT
#
# Depending on SHAP/model version, binary classification may return:
#
# (N, features)
#
# OR
#
# (N, features, 2)
#
# If there are two outputs, select class 1 = Depression.
# ======================================================================

if shap_values.values.ndim == 3:

    print(
        "\nMulti-output SHAP values detected."
    )

    print(
        "Selecting class 1 = Depression."
    )


    shap_values = shap.Explanation(

        values=
            shap_values.values[
                :,
                :,
                1
            ],

        base_values=

            shap_values.base_values[
                :,
                1
            ]

            if np.ndim(
                shap_values.base_values
            ) > 1

            else shap_values.base_values,

        data=
            shap_values.data,

        feature_names=
            encoded_feature_names

    )


# ======================================================================
# 24. SHAP FEATURE IMPORTANCE TABLE
#
# Global SHAP importance =
#
# mean absolute SHAP value across respondents.
# ======================================================================

mean_abs_shap = (

    np.abs(
        shap_values.values
    )

    .mean(
        axis=0
    )

)


shap_importance = pd.DataFrame({

    "Feature":
        encoded_feature_names,

    "Mean_Absolute_SHAP":
        mean_abs_shap

})


shap_importance = (

    shap_importance

    .sort_values(

        "Mean_Absolute_SHAP",

        ascending=False

    )

    .reset_index(
        drop=True
    )

)


shap_importance.insert(

    0,

    "Rank",

    np.arange(

        1,

        len(
            shap_importance
        )
        + 1

    )

)


print(
    "\n============================================================"
)

print(
    "TOP SHAP FEATURES"
)

print(
    "============================================================"
)


print(

    shap_importance

    .head(
        20
    )

    .round(5)

    .to_string(
        index=False
    )

)

# ======================================================================
# 25. SHAP BEESWARM PLOT
#
# Shows:
#
# 1. Feature importance
# 2. Direction of feature effects
# 3. Distribution of SHAP values
#
# Positive SHAP value:
# pushes prediction toward depression
#
# Negative SHAP value:
# pushes prediction away from depression
# ======================================================================

plt.figure()


shap.plots.beeswarm(

    shap_values,

    max_display=
        TOP_N_FEATURES,

    show=False

)


plt.title(

    "Gradient Boosting SHAP Summary Plot"

)


plt.tight_layout()


plt.savefig(

    shap_beeswarm_path,

    dpi=300,

    bbox_inches="tight"

)


plt.show()


# ======================================================================
# 26. SHAP HORIZONTAL BAR PLOT
#
# Mean absolute SHAP values.
#
# Larger value =
# greater overall contribution to model predictions.
# ======================================================================

plt.figure()


shap.plots.bar(

    shap_values,

    max_display=
        TOP_N_FEATURES,

    show=False

)


plt.title(

    "Gradient Boosting SHAP Feature Importance"

)


plt.tight_layout()


plt.savefig(

    shap_bar_path,

    dpi=300,

    bbox_inches="tight"

)


plt.show()


# ======================================================================
# 27. SAVE SHAP IMPORTANCE TO EXCEL
# ======================================================================

with pd.ExcelWriter(

    shap_excel_path,

    engine="openpyxl"

) as writer:


    shap_importance.to_excel(

        writer,

        sheet_name=
            "SHAP_Importance",

        index=False

    )


# ======================================================================
# 28. FINAL OUTPUT
# ======================================================================

print(
    "\n============================================================"
)

print(
    "SHAP ANALYSIS COMPLETE"
)

print(
    "============================================================"
)


print(
    "\nSHAP importance table:"
)

print(
    shap_excel_path
)


print(
    "\nSHAP beeswarm plot:"
)

print(
    shap_beeswarm_path
)


print(
    "\nSHAP bar plot:"
)

print(
    shap_bar_path
)