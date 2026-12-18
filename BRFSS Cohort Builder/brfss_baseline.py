# ======================================================================
# BRFSS 2025 CAPSTONE
# BASELINE MODEL COMPARISON USING 5-FOLD CROSS-VALIDATION
#
# Models:
#   1. Logistic Regression
#   2. Random Forest
#   3. Gradient Boosting
#
# BASELINE ANALYSIS:
#   - No imputation
#   - Complete cases only
#   - No SMOTE
#   - No oversampling / undersampling
#   - No class weighting
#   - No threshold optimization
#   - Standard classification threshold = 0.50
#
# Cross-validation:
#   Stratified 5-fold CV
#
# Primary metrics:
#   Sensitivity
#   False Negative Rate
#
# Secondary metrics:
#   AUC
#   Specificity
#   F1
#   Precision
#   Accuracy
#   Balanced Accuracy
#   High-sensitivity partial AUC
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
    make_onehot_encoder,
)

from sklearn.base import clone

from sklearn.model_selection import StratifiedKFold

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import (
    OrdinalEncoder
)

from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)

from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    f1_score,
    precision_score,
    accuracy_score,
    balanced_accuracy_score
)


# ======================================================================
# 2. SETTINGS
# ======================================================================

RANDOM_SEED = 2026

N_FOLDS = 5

CLASSIFICATION_THRESHOLD = 0.50

MIN_SENSITIVITY_PAUC = 0.80


# ======================================================================
# 3. FILE PATH
# ======================================================================

output_path = (
    file_path.parent
    / "BRFSS2025_5Fold_Model_Comparison.xlsx"
)


roc_plot_path = (
    file_path.parent
    / "BRFSS2025_5Fold_ROC_Curves.png"
)


# ======================================================================
# 4. READ ANALYTICAL DATA
# ======================================================================

print("\nReading BRFSS analytical file...")


brfss = pd.read_excel(
    file_path,
    sheet_name="Analytical_Data"
)


print("\nOriginal dataset dimensions:")

print(
    brfss.shape
)


print("\nVariables:")

print(
    brfss.columns.tolist()
)


# ======================================================================
# 5. CLEAN DEPRESSION OUTCOME
#
# Supports:
#   1 / 0
#   Yes / No
# ======================================================================

brfss["depression"] = (
    brfss["depression"]
    .apply(clean_depression)
)


# Remove respondents missing the outcome

brfss = brfss.loc[
    brfss["depression"].notna()
].copy()


brfss["depression"] = (
    brfss["depression"]
    .astype(int)
)


# ======================================================================
# 6. CHECK OUTCOME DISTRIBUTION
# ======================================================================

print("\nDepression distribution:")


print(
    brfss["depression"]
    .value_counts()
    .sort_index()
)


print("\nDepression percentages:")


print(
    (
        brfss["depression"]
        .value_counts(normalize=True)
        .sort_index()
        * 100
    ).round(2)
)


# ======================================================================
# 7. DEFINE PREDICTORS
#
# Excluded:
#
# depression
#     Outcome
#
# mh_days
# mh_category
# frequent_distress
#     Closely related mental-health outcomes / target leakage
#
# SEQNO
#     Identifier
#
# _STATE
#     Duplicate of state_name
#
# _PSU
# _STSTR
# _LLCPWT
#     Survey-design variables
#
# n_missing_main
# complete_case_main
#     Missingness indicators
# ======================================================================

predictors = [

    # --------------------------------------------------
    # Geography
    # --------------------------------------------------

    "state_name",
    "urban_rural",

    # --------------------------------------------------
    # Demographics
    # --------------------------------------------------

    "race_eth",
    "age_group",
    "sex",
    "marital_status",
    "veteran",

    # --------------------------------------------------
    # Socioeconomic
    # --------------------------------------------------

    "education",
    "income",
    "employment",
    "housing",
    "children_cat",

    # --------------------------------------------------
    # Healthcare access
    # --------------------------------------------------

    "insured",
    "insurance_source",
    "personal_provider",
    "cost_barrier",
    "routine_checkup",

    # --------------------------------------------------
    # Health behaviors
    # --------------------------------------------------

    "smoking_status",
    "current_ecig",
    "binge_drinking",
    "heavy_drinking",
    "physically_active",
    "sleep_hours",
    "bmi_category",

    # --------------------------------------------------
    # General health
    # --------------------------------------------------

    "general_health",
    "physical_health_days",

    # --------------------------------------------------
    # Chronic conditions
    # --------------------------------------------------

    "diabetes_status",
    "copd",
    "stroke",
    "arthritis",
    "heart_attack",
    "coronary_hd",
    "asthma",
    "kidney_disease",

    # --------------------------------------------------
    # Disability
    # --------------------------------------------------

    "hearing_difficulty",
    "vision_difficulty",
    "cognitive_difficulty",
    "walking_difficulty",
    "selfcare_difficulty",
    "independent_difficulty"
]


# ======================================================================
# 8. CHECK THAT ALL VARIABLES EXIST
# ======================================================================

missing_variables = [

    variable

    for variable in predictors

    if variable not in brfss.columns
]


if len(missing_variables) > 0:

    raise ValueError(

        "Variables not found in dataset: "

        + ", ".join(
            missing_variables
        )

    )


# ======================================================================
# 9. DEFINE NUMERIC AND CATEGORICAL VARIABLES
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
# 10. PREPARE ANALYTICAL DATA
# ======================================================================

model_data = brfss[

    ["depression"]

    + predictors

].copy()


# ======================================================================
# 11. CONVERT MISSING STRINGS TO ACTUAL MISSING VALUES
#
# This does NOT impute anything.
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


# Numeric variables

for variable in numeric_predictors:

    model_data[variable] = (

        pd.to_numeric(

            model_data[variable],

            errors="coerce"

        )

    )


# ======================================================================
# 12. DISPLAY MISSING DATA BEFORE COMPLETE-CASE RESTRICTION
# ======================================================================

missing_summary = pd.DataFrame({

    "Variable":

        model_data.columns,

    "Missing_N":

        model_data.isna()
        .sum()
        .values,

    "Missing_Percent":

        (
            model_data.isna()
            .mean()
            .values
            * 100
        )

})


missing_summary = (

    missing_summary

    .sort_values(

        "Missing_Percent",

        ascending=False

    )

    .reset_index(
        drop=True
    )

)


print(
    "\n============================================================"
)

print(
    "MISSING DATA SUMMARY"
)

print(
    "============================================================"
)


print(

    missing_summary

    .to_string(
        index=False
    )

)


# ======================================================================
# 13. COMPLETE-CASE BASELINE ANALYSIS
#
# IMPORTANT:
#
# No missing values are imputed.
#
# A respondent is retained only if ALL variables used in the models
# are observed.
# ======================================================================

n_before = len(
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

)


n_after = len(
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
    f"Before complete-case restriction: "
    f"{n_before:,}"
)


print(
    f"Complete cases: "
    f"{n_after:,}"
)


print(
    f"Excluded because of missing predictor(s): "
    f"{n_before - n_after:,}"
)


print(
    f"Percent retained: "
    f"{100 * n_after / n_before:.2f}%"
)


# ======================================================================
# 14. OUTCOME DISTRIBUTION IN COMPLETE-CASE SAMPLE
# ======================================================================

print(
    "\nComplete-case depression counts:"
)


print(

    complete_data["depression"]

    .value_counts()

    .sort_index()

)


print(
    "\nComplete-case depression percentages:"
)


print(

    (
        complete_data["depression"]

        .value_counts(
            normalize=True
        )

        .sort_index()

        * 100
    )

    .round(2)

)


# ======================================================================
# 15. DEFINE X AND Y
# ======================================================================

X = complete_data[

    predictors

].copy()


y = complete_data[

    "depression"

].astype(int).copy()


# ======================================================================
# 16. ONE-HOT ENCODER
#
# Used for:
#   Logistic Regression
#   Random Forest
# ======================================================================

onehot_encoder = make_onehot_encoder()


onehot_preprocessor = ColumnTransformer(

    transformers=[

        (

            "categorical",

            onehot_encoder,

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
# 17. ORDINAL ENCODER FOR GRADIENT BOOSTING
#
# HistGradientBoosting is used because the BRFSS dataset is large.
#
# Categorical variables are converted to integer category codes.
# ======================================================================

ordinal_encoder = OrdinalEncoder(

    handle_unknown="use_encoded_value",

    unknown_value=-1,

    dtype=np.float32

)


boost_preprocessor = ColumnTransformer(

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


# Categorical variables are first after transformation

categorical_indices = list(

    range(

        len(
            categorical_predictors
        )

    )

)


# ======================================================================
# 18. DEFINE THE THREE MODELS
# ======================================================================


# ----------------------------------------------------------------------
# MODEL 1: LOGISTIC REGRESSION
# ----------------------------------------------------------------------

logistic_model = Pipeline(

    steps=[

        (

            "preprocess",

            onehot_preprocessor

        ),

        (

            "model",

            LogisticRegression(

                max_iter=1000,

                solver="lbfgs",

                random_state=
                    RANDOM_SEED

            )

        )

    ]

)


# ----------------------------------------------------------------------
# MODEL 2: RANDOM FOREST
#
# No class weights.
# No resampling.
# ----------------------------------------------------------------------

random_forest_model = Pipeline(

    steps=[

        (

            "preprocess",

            onehot_preprocessor

        ),

        (

            "model",

            RandomForestClassifier(

                n_estimators=200,

                max_features="sqrt",

                random_state=
                    RANDOM_SEED,

                n_jobs=-1

            )

        )

    ]

)


# ----------------------------------------------------------------------
# MODEL 3: GRADIENT BOOSTING
#
# Histogram-based gradient boosting is computationally more practical
# for this large BRFSS dataset.
#
# No class weights.
# No resampling.
# ----------------------------------------------------------------------

gradient_boosting_model = Pipeline(

    steps=[

        (

            "preprocess",

            boost_preprocessor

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
# 19. STORE MODELS
# ======================================================================

models = {

    "Logistic Regression":
        logistic_model,

    "Random Forest":
        random_forest_model,

    "Gradient Boosting":
        gradient_boosting_model

}


# ======================================================================
# 20. CREATE EXACT SAME 5 FOLDS FOR ALL MODELS
# ======================================================================

cv = StratifiedKFold(

    n_splits=
        N_FOLDS,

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


print(

    f"\nCreated "
    f"{N_FOLDS} "
    f"stratified folds."

)


# ======================================================================
# 21. HIGH-SENSITIVITY PARTIAL AUC
#
# Calculates normalized partial area over:
#
# Sensitivity = 0.80 to 1.00
#
# Larger values indicate better specificity while operating in the
# high-sensitivity portion of the ROC curve.
# ======================================================================

def high_sensitivity_pauc(

    y_true,

    y_probability,

    min_sensitivity=0.80

):


    fpr, tpr, _ = roc_curve(

        y_true,

        y_probability

    )


    specificity = (

        1
        - fpr

    )


    roc_table = pd.DataFrame({

        "Sensitivity":
            tpr,

        "Specificity":
            specificity

    })


    # For duplicate sensitivities,
    # keep highest specificity

    roc_table = (

        roc_table

        .groupby(

            "Sensitivity",

            as_index=False

        )

        ["Specificity"]

        .max()

        .sort_values(

            "Sensitivity"

        )

    )


    sensitivity = (

        roc_table[
            "Sensitivity"
        ]

        .to_numpy()

    )


    specificity = (

        roc_table[
            "Specificity"
        ]

        .to_numpy()

    )


    # Boundary at sensitivity = 0.80

    spec_at_min = np.interp(

        min_sensitivity,

        sensitivity,

        specificity

    )


    # Boundary at sensitivity = 1.00

    spec_at_one = np.interp(

        1.0,

        sensitivity,

        specificity

    )


    mask = (

        (
            sensitivity
            > min_sensitivity
        )

        &

        (
            sensitivity
            < 1.0
        )

    )


    sens_region = np.concatenate([

        [
            min_sensitivity
        ],

        sensitivity[
            mask
        ],

        [
            1.0
        ]

    ])


    spec_region = np.concatenate([

        [
            spec_at_min
        ],

        specificity[
            mask
        ],

        [
            spec_at_one
        ]

    ])


    # np.trapezoid replaces deprecated np.trapz

    raw_area = np.trapezoid(

        spec_region,

        sens_region

    )


    # Normalize to 0-1

    normalized_area = (

        raw_area

        /

        (
            1
            - min_sensitivity
        )

    )


    return normalized_area


# ======================================================================
# 22. FUNCTION TO CALCULATE MODEL METRICS
# ======================================================================

def calculate_metrics(

    y_true,

    probabilities,

    threshold=0.50

):


    predicted = (

        probabilities

        >= threshold

    ).astype(int)


    tn, fp, fn, tp = (

        confusion_matrix(

            y_true,

            predicted,

            labels=[
                0,
                1
            ]

        )

        .ravel()

    )


    # --------------------------------------------------------------
    # Sensitivity
    # --------------------------------------------------------------

    sensitivity = (

        tp
        /
        (
            tp + fn
        )

        if (
            tp + fn
        ) > 0

        else np.nan

    )


    # --------------------------------------------------------------
    # False Negative Rate
    # --------------------------------------------------------------

    false_negative_rate = (

        fn
        /
        (
            tp + fn
        )

        if (
            tp + fn
        ) > 0

        else np.nan

    )


    # --------------------------------------------------------------
    # Specificity
    # --------------------------------------------------------------

    specificity = (

        tn
        /
        (
            tn + fp
        )

        if (
            tn + fp
        ) > 0

        else np.nan

    )


    # --------------------------------------------------------------
    # Precision
    # --------------------------------------------------------------

    precision = precision_score(

        y_true,

        predicted,

        zero_division=0

    )


    # --------------------------------------------------------------
    # F1
    # --------------------------------------------------------------

    f1 = f1_score(

        y_true,

        predicted,

        zero_division=0

    )


    # --------------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------------

    accuracy = accuracy_score(

        y_true,

        predicted

    )


    # --------------------------------------------------------------
    # Balanced Accuracy
    # --------------------------------------------------------------

    balanced_accuracy = (

        balanced_accuracy_score(

            y_true,

            predicted

        )

    )


    # --------------------------------------------------------------
    # AUC
    # --------------------------------------------------------------

    auc = roc_auc_score(

        y_true,

        probabilities

    )


    # --------------------------------------------------------------
    # Partial AUC
    # --------------------------------------------------------------

    partial_auc = high_sensitivity_pauc(

        y_true,

        probabilities,

        min_sensitivity=
            MIN_SENSITIVITY_PAUC

    )


    return {

        "Sensitivity":
            sensitivity,

        "False_Negative_Rate":
            false_negative_rate,

        "Specificity":
            specificity,

        "Precision":
            precision,

        "F1":
            f1,

        "Accuracy":
            accuracy,

        "Balanced_Accuracy":
            balanced_accuracy,

        "AUC":
            auc,

        "Partial_AUC_High_Sensitivity":
            partial_auc,

        "TP":
            tp,

        "FN":
            fn,

        "TN":
            tn,

        "FP":
            fp

    }


# ======================================================================
# 23. RUN 5-FOLD CROSS-VALIDATION
#
# Each observation serves as validation data exactly once.
#
# EXACT SAME folds are used for all 3 models.
# ======================================================================

fold_results = []


oof_predictions = {}


for model_name, base_model in models.items():


    print(
        "\n============================================================"
    )

    print(
        model_name.upper()
    )

    print(
        "============================================================"
    )


    # --------------------------------------------------------------
    # Out-of-fold predicted probabilities
    # --------------------------------------------------------------

    oof_probability = np.full(

        len(X),

        np.nan,

        dtype=float

    )


    # --------------------------------------------------------------
    # Loop through same five folds
    # --------------------------------------------------------------

    for fold_number, (

        train_index,

        validation_index

    ) in enumerate(

        folds,

        start=1

    ):


        print(

            f"{model_name}: "

            f"Fold "
            f"{fold_number}/"
            f"{N_FOLDS}"

        )


        # ----------------------------------------------------------
        # Training fold
        # ----------------------------------------------------------

        X_train = X.iloc[

            train_index

        ]


        y_train = y.iloc[

            train_index

        ]


        # ----------------------------------------------------------
        # Validation fold
        # ----------------------------------------------------------

        X_validation = X.iloc[

            validation_index

        ]


        y_validation = y.iloc[

            validation_index

        ]


        # ----------------------------------------------------------
        # Fresh copy of model
        # ----------------------------------------------------------

        model = clone(

            base_model

        )


        # ----------------------------------------------------------
        # Fit model
        # ----------------------------------------------------------

        model.fit(

            X_train,

            y_train

        )


        # ----------------------------------------------------------
        # Predicted probability of depression = 1
        # ----------------------------------------------------------

        probability = (

            model

            .predict_proba(

                X_validation

            )

            [:, 1]

        )


        # ----------------------------------------------------------
        # Store OOF predictions
        # ----------------------------------------------------------

        oof_probability[

            validation_index

        ] = probability


        # ----------------------------------------------------------
        # Metrics using STANDARD 0.50 threshold
        # ----------------------------------------------------------

        metrics = calculate_metrics(

            y_validation,

            probability,

            threshold=
                CLASSIFICATION_THRESHOLD

        )


        metrics["Model"] = (

            model_name

        )


        metrics["Fold"] = (

            fold_number

        )


        metrics["Validation_N"] = (

            len(
                validation_index
            )

        )


        fold_results.append(

            metrics

        )


    # Store complete OOF predictions for this model

    oof_predictions[

        model_name

    ] = oof_probability


# ======================================================================
# 24. FOLD-LEVEL RESULTS
# ======================================================================

fold_results = pd.DataFrame(

    fold_results

)


columns_order = [

    "Model",

    "Fold",

    "Validation_N",

    "Sensitivity",

    "False_Negative_Rate",

    "Specificity",

    "Precision",

    "F1",

    "Accuracy",

    "Balanced_Accuracy",

    "AUC",

    "Partial_AUC_High_Sensitivity",

    "TP",

    "FN",

    "TN",

    "FP"

]


fold_results = fold_results[

    columns_order

]


print(
    "\n============================================================"
)

print(
    "5-FOLD RESULTS"
)

print(
    "============================================================"
)


print(

    fold_results

    .round(4)

    .to_string(

        index=False

    )

)


# ======================================================================
# 25. MEAN AND STANDARD DEVIATION ACROSS 5 FOLDS
# ======================================================================

metric_names = [

    "Sensitivity",

    "False_Negative_Rate",

    "Specificity",

    "Precision",

    "F1",

    "Accuracy",

    "Balanced_Accuracy",

    "AUC",

    "Partial_AUC_High_Sensitivity"

]


summary_rows = []


for model_name in models.keys():


    model_fold_results = (

        fold_results.loc[

            fold_results[
                "Model"
            ]

            == model_name

        ]

    )


    row = {

        "Model":
            model_name

    }


    for metric in metric_names:


        row[

            f"{metric}_Mean"

        ] = (

            model_fold_results[

                metric

            ]

            .mean()

        )


        row[

            f"{metric}_SD"

        ] = (

            model_fold_results[

                metric

            ]

            .std(

                ddof=1

            )

        )


    summary_rows.append(

        row

    )


cv_summary = pd.DataFrame(

    summary_rows

)


print(
    "\n============================================================"
)

print(
    "5-FOLD CROSS-VALIDATION SUMMARY"
)

print(
    "MEAN ± STANDARD DEVIATION"
)

print(
    "============================================================"
)


for index, row in cv_summary.iterrows():


    print(

        f"\n{row['Model']}"

    )


    for metric in metric_names:


        print(

            f"{metric}: "

            f"{row[f'{metric}_Mean']:.4f} "

            f"± "

            f"{row[f'{metric}_SD']:.4f}"

        )


# ======================================================================
# 26. POOLED OUT-OF-FOLD PERFORMANCE
#
# Every respondent's probability comes from a model that was NOT
# trained on that respondent.
# ======================================================================

pooled_results = []


for model_name in models.keys():


    probability = (

        oof_predictions[

            model_name

        ]

    )


    metrics = calculate_metrics(

        y,

        probability,

        threshold=
            CLASSIFICATION_THRESHOLD

    )


    metrics["Model"] = (

        model_name

    )


    pooled_results.append(

        metrics

    )


pooled_results = pd.DataFrame(

    pooled_results

)


pooled_results = pooled_results[

    [

        "Model",

        "Sensitivity",

        "False_Negative_Rate",

        "Specificity",

        "Precision",

        "F1",

        "Accuracy",

        "Balanced_Accuracy",

        "AUC",

        "Partial_AUC_High_Sensitivity",

        "TP",

        "FN",

        "TN",

        "FP"

    ]

]


print(
    "\n============================================================"
)

print(
    "POOLED OUT-OF-FOLD PERFORMANCE"
)

print(
    "============================================================"
)


print(

    pooled_results

    .round(4)

    .to_string(

        index=False

    )

)


# ======================================================================
# 27. CREATE OUT-OF-FOLD PREDICTION DATASET
# ======================================================================

oof_data = pd.DataFrame({

    "Actual_Depression":

        y.to_numpy()

})


for model_name in models.keys():


    safe_name = (

        model_name

        .replace(

            " ",

            "_"

        )

    )


    probability = (

        oof_predictions[

            model_name

        ]

    )


    oof_data[

        f"{safe_name}_Probability"

    ] = probability


    oof_data[

        f"{safe_name}_Prediction"

    ] = (

        probability

        >= CLASSIFICATION_THRESHOLD

    ).astype(int)


# ======================================================================
# 28. ROC CURVES USING OUT-OF-FOLD PREDICTIONS
# ======================================================================

plt.figure(

    figsize=(

        8,

        6

    )

)


for model_name in models.keys():


    probability = (

        oof_predictions[

            model_name

        ]

    )


    fpr, tpr, _ = roc_curve(

        y,

        probability

    )


    auc_value = roc_auc_score(

        y,

        probability

    )


    plt.plot(

        fpr,

        tpr,

        label=(

            f"{model_name} "

            f"(AUC={auc_value:.3f})"

        )

    )


# Reference line

plt.plot(

    [0, 1],

    [0, 1],

    linestyle="--",

    linewidth=1

)


plt.xlabel(

    "False Positive Rate"

)


plt.ylabel(

    "Sensitivity"

)


plt.title(

    "5-Fold Cross-Validated ROC Curves"

)


plt.legend()


plt.tight_layout()


plt.savefig(

    roc_plot_path,

    dpi=300,

    bbox_inches="tight"

)


plt.show()


# ======================================================================
# 29. SAVE RESULTS TO EXCEL
# ======================================================================

with pd.ExcelWriter(

    output_path,

    engine="openpyxl"

) as writer:


    # --------------------------------------------------------------
    # Fold-level results
    # --------------------------------------------------------------

    fold_results.to_excel(

        writer,

        sheet_name="Fold_Results",

        index=False

    )


    # --------------------------------------------------------------
    # Mean / SD across five folds
    # --------------------------------------------------------------

    cv_summary.to_excel(

        writer,

        sheet_name="CV_Mean_SD",

        index=False

    )


    # --------------------------------------------------------------
    # Pooled out-of-fold metrics
    # --------------------------------------------------------------

    pooled_results.to_excel(

        writer,

        sheet_name="Pooled_OOF",

        index=False

    )


    # --------------------------------------------------------------
    # Original missingness
    # --------------------------------------------------------------

    missing_summary.to_excel(

        writer,

        sheet_name="Missingness",

        index=False

    )


    # --------------------------------------------------------------
    # Individual out-of-fold predictions
    # --------------------------------------------------------------

    oof_data.to_excel(

        writer,

        sheet_name="OOF_Predictions",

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

    f"\nResults saved to:\n"
    f"{output_path}"

)


print(

    f"\nROC plot saved to:\n"
    f"{roc_plot_path}"

)


print(
    "\nBaseline analysis settings:"
)


print(
    "- Complete cases only"
)


print(
    "- No imputation"
)


print(
    "- No SMOTE"
)


print(
    "- No oversampling"
)


print(
    "- No undersampling"
)


print(
    "- No class weighting"
)


print(
    "- No threshold optimization"
)


print(
    "- Classification threshold = 0.50"
)


print(
    "- Stratified 5-fold cross-validation"
)