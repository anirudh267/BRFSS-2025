# ======================================================================
# BRFSS 2025 CAPSTONE
# SENSITIVITY ANALYSIS 1: MISSING-DATA IMPUTATION
#
# PURPOSE:
# Compare Logistic Regression, Random Forest, and Gradient Boosting
# after retaining respondents with missing predictor information and
# imputing those predictors within each cross-validation training fold.
#
# MISSING-DATA METHOD:
#   Numeric predictors:
#       Median imputation
#
#   Categorical predictors:
#       Most-frequent-category imputation
#
# IMPORTANT:
#   - Imputation occurs INSIDE each CV training fold.
#   - Validation-fold data are never used to estimate imputation values.
#   - No SMOTE
#   - No oversampling
#   - No undersampling
#   - No class weighting
#   - No threshold optimization
#   - Classification threshold = 0.50
#
# MODELS:
#   1. Logistic Regression
#   2. Random Forest
#   3. Gradient Boosting
#
# CROSS-VALIDATION:
#   Stratified 5-fold CV
#
# PRIMARY METRICS:
#   Sensitivity
#   False-Negative Rate
#
# SECONDARY METRICS:
#   AUC
#   Specificity
#   Precision
#   F1
#   Accuracy
#   Balanced Accuracy
#   High-sensitivity partial AUC
#
# INPUT:
# BRFSS2025_AllStates_Analytical_File.xlsx in the project root
#
# OUTPUT:
# BRFSS2025_5Fold_Imputation_Sensitivity_Analysis.xlsx
# BRFSS2025_5Fold_Imputation_ROC_Curves.png
# ======================================================================


# ======================================================================
# 1. IMPORT PACKAGES
# ======================================================================

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from brfss_common import (
    ANALYTICAL_FILE_PATH as file_path,
    clean_categorical_value,
    clean_depression,
    make_onehot_encoder,
)

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import OrdinalEncoder

from sklearn.impute import SimpleImputer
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
    precision_score,
    f1_score,
    accuracy_score,
    balanced_accuracy_score
)


warnings.filterwarnings("ignore")


# ======================================================================
# 2. ANALYSIS SETTINGS
# ======================================================================

RANDOM_SEED = 2026

N_FOLDS = 5

CLASSIFICATION_THRESHOLD = 0.50

MIN_SENSITIVITY_PAUC = 0.80


# ======================================================================
# 3. FILE PATHS
# ======================================================================

# Previous complete-case baseline file

baseline_results_path = (
    file_path.parent
    / "BRFSS2025_5Fold_Model_Comparison.xlsx"
)


# New sensitivity-analysis results

output_path = (
    file_path.parent
    / "BRFSS2025_5Fold_Imputation_Sensitivity_Analysis.xlsx"
)


roc_plot_path = (
    file_path.parent
    / "BRFSS2025_5Fold_Imputation_ROC_Curves.png"
)


# ======================================================================
# 4. READ BRFSS ANALYTICAL FILE
# ======================================================================

print("\n============================================================")
print("READING BRFSS DATA")
print("============================================================")


brfss = pd.read_excel(
    file_path,
    sheet_name="Analytical_Data"
)


print(
    f"\nOriginal rows: {len(brfss):,}"
)

print(
    f"Original columns: {brfss.shape[1]:,}"
)


# ======================================================================
# 5. CLEAN DEPRESSION OUTCOME
# ======================================================================

brfss["depression"] = (
    brfss["depression"]
    .apply(clean_depression)
)


# ======================================================================
# 6. EXCLUDE ONLY MISSING OUTCOME
#
# Predictor missingness is retained for imputation.
# ======================================================================

n_original = len(brfss)


brfss = (
    brfss
    .loc[
        brfss["depression"].notna()
    ]
    .copy()
)


brfss["depression"] = (
    brfss["depression"]
    .astype(np.int8)
)


print(
    f"\nValid depression outcome N: {len(brfss):,}"
)


print(
    f"Missing outcome excluded: {n_original - len(brfss):,}"
)


# ======================================================================
# 7. OUTCOME DISTRIBUTION
# ======================================================================

print("\nDepression counts:")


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
# 8. DEFINE PREDICTORS
#
# SAME predictors as baseline model comparison.
#
# Excluded:
#   depression
#       Outcome
#
#   mh_days
#   mh_category
#   frequent_distress
#       Mental-health target leakage
#
#   SEQNO
#       Identifier
#
#   _STATE
#       Duplicate of state_name
#
#   _PSU
#   _STSTR
#   _LLCPWT
#       Survey-design variables
#
#   n_missing_main
#   complete_case_main
#       Missingness indicators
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
# 9. VERIFY THAT ALL PREDICTORS EXIST
# ======================================================================

missing_variables = [
    variable
    for variable in predictors
    if variable not in brfss.columns
]


if missing_variables:

    raise ValueError(
        "These variables are not present in the analytical file:\n"
        + ", ".join(missing_variables)
    )


# ======================================================================
# 10. DEFINE NUMERIC AND CATEGORICAL VARIABLES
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


print(
    f"\nCategorical predictors: {len(categorical_predictors)}"
)

print(
    f"Numeric predictors: {len(numeric_predictors)}"
)


# ======================================================================
# 11. CREATE MODEL DATASET
#
# IMPORTANT:
# Do NOT drop missing predictors here.
# ======================================================================

model_data = (
    brfss[
        ["depression"] + predictors
    ]
    .copy()
)


# ======================================================================
# 12. ROBUST CATEGORICAL CLEANING
#
# This explicitly returns ordinary np.nan rather than pandas pd.NA.
#
# This fixes:
# TypeError: boolean value of NA is ambiguous
# ======================================================================

for variable in categorical_predictors:

    model_data[variable] = (
        model_data[variable]
        .map(clean_categorical_value)
        .astype(object)
    )


# ======================================================================
# 13. CLEAN NUMERIC VARIABLES
# ======================================================================

for variable in numeric_predictors:

    model_data[variable] = pd.to_numeric(
        model_data[variable],
        errors="coerce"
    )


# ======================================================================
# 14. FORCE ALL MISSING VALUES TO STANDARD np.nan
#
# This is an additional safety step.
# ======================================================================

for variable in categorical_predictors:

    values = model_data[variable].to_numpy(
        dtype=object
    )

    values = np.array(
        [
            np.nan if pd.isna(value)
            else value
            for value in values
        ],
        dtype=object
    )

    model_data[variable] = values


# ======================================================================
# 15. VERIFY NO pandas pd.NA OBJECTS REMAIN
# ======================================================================

print("\n============================================================")
print("VERIFYING MISSING-VALUE FORMAT")
print("============================================================")


pd_na_columns = []


for variable in categorical_predictors:

    contains_pd_na = any(
        value is pd.NA
        for value in model_data[variable].to_numpy(
            dtype=object
        )
    )

    if contains_pd_na:
        pd_na_columns.append(variable)


if pd_na_columns:

    raise RuntimeError(
        "pd.NA values remain in these columns:\n"
        + ", ".join(pd_na_columns)
    )


print(
    "No pd.NA objects remain."
)

print(
    "Categorical missing values are standard np.nan."
)


# ======================================================================
# 16. CHECK FOR COMPLETELY MISSING VARIABLES
#
# A completely missing feature cannot be imputed reliably.
# ======================================================================

all_missing_variables = [
    variable
    for variable in predictors
    if model_data[variable].isna().all()
]


if all_missing_variables:

    raise ValueError(
        "These predictors are completely missing:\n"
        + ", ".join(all_missing_variables)
    )


print(
    "No predictor is completely missing."
)


# ======================================================================
# 17. MISSINGNESS SUMMARY
# ======================================================================

missing_summary = pd.DataFrame({

    "Variable":
        predictors,

    "Missing_N":
        model_data[predictors]
        .isna()
        .sum()
        .values,

    "Missing_Percent":
        (
            model_data[predictors]
            .isna()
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
    .reset_index(drop=True)
)


print("\n============================================================")
print("MISSINGNESS BEFORE IMPUTATION")
print("============================================================")


print(
    missing_summary
    .round(2)
    .to_string(index=False)
)


# ======================================================================
# 18. SAMPLE-SIZE COMPARISON
# ======================================================================

complete_case_n = (
    model_data
    .dropna(
        subset=predictors
    )
    .shape[0]
)


imputation_n = len(
    model_data
)


sample_comparison = pd.DataFrame({

    "Analysis": [
        "Baseline complete-case",
        "Imputation sensitivity analysis"
    ],

    "N": [
        complete_case_n,
        imputation_n
    ]

})


sample_comparison[
    "Percent_of_Valid_Outcome_Cohort"
] = (
    sample_comparison["N"]
    / imputation_n
    * 100
)


print("\n============================================================")
print("SAMPLE SIZE COMPARISON")
print("============================================================")


print(
    sample_comparison
    .round(2)
    .to_string(index=False)
)


# ======================================================================
# 19. DEFINE X AND y
#
# All respondents with valid depression outcome are retained.
# ======================================================================

X = (
    model_data[predictors]
    .copy()
    .reset_index(drop=True)
)


y = (
    model_data["depression"]
    .astype(int)
    .reset_index(drop=True)
)


# ======================================================================
# 20. ONE-HOT ENCODER COMPATIBILITY
#
# The shared factory is imported from brfss_common and used below.
# ======================================================================

# ======================================================================
# 21. NUMERIC IMPUTATION PIPELINE
#
# Median is estimated from TRAINING fold only.
# ======================================================================

numeric_pipeline = Pipeline(

    steps=[

        (
            "imputer",

            SimpleImputer(
                missing_values=np.nan,
                strategy="median"
            )
        )

    ]

)


# ======================================================================
# 22. CATEGORICAL PIPELINE FOR LOGISTIC + RANDOM FOREST
#
# Most frequent category is estimated from TRAINING fold only.
# ======================================================================

categorical_onehot_pipeline = Pipeline(

    steps=[

        (
            "imputer",

            SimpleImputer(
                missing_values=np.nan,
                strategy="most_frequent"
            )
        ),

        (
            "encoder",

            make_onehot_encoder()
        )

    ]

)


# ======================================================================
# 23. PREPROCESSOR FOR LOGISTIC + RANDOM FOREST
# ======================================================================

onehot_preprocessor = ColumnTransformer(

    transformers=[

        (
            "categorical",
            categorical_onehot_pipeline,
            categorical_predictors
        ),

        (
            "numeric",
            numeric_pipeline,
            numeric_predictors
        )

    ],

    remainder="drop"
)


# ======================================================================
# 24. CATEGORICAL PIPELINE FOR GRADIENT BOOSTING
# ======================================================================

categorical_ordinal_pipeline = Pipeline(

    steps=[

        (
            "imputer",

            SimpleImputer(
                missing_values=np.nan,
                strategy="most_frequent"
            )
        ),

        (
            "encoder",

            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                dtype=np.float32
            )
        )

    ]

)


# ======================================================================
# 25. PREPROCESSOR FOR GRADIENT BOOSTING
# ======================================================================

boost_preprocessor = ColumnTransformer(

    transformers=[

        (
            "categorical",
            categorical_ordinal_pipeline,
            categorical_predictors
        ),

        (
            "numeric",
            numeric_pipeline,
            numeric_predictors
        )

    ],

    remainder="drop"
)


# ======================================================================
# 26. CATEGORICAL FEATURE INDICES FOR HISTGRADIENTBOOSTING
#
# Categorical variables are placed first by ColumnTransformer.
# ======================================================================

categorical_indices = list(
    range(
        len(categorical_predictors)
    )
)


# ======================================================================
# 27. DEFINE LOGISTIC REGRESSION
# ======================================================================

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
                random_state=RANDOM_SEED
            )
        )

    ]

)


# ======================================================================
# 28. DEFINE RANDOM FOREST
#
# No class weighting.
# ======================================================================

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
                random_state=RANDOM_SEED,
                n_jobs=-1
            )
        )

    ]

)


# ======================================================================
# 29. DEFINE GRADIENT BOOSTING
#
# Same specification as baseline analysis.
# ======================================================================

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
                categorical_features=categorical_indices,
                random_state=RANDOM_SEED
            )
        )

    ]

)


# ======================================================================
# 30. STORE THE THREE MODELS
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
# 31. CREATE IDENTICAL STRATIFIED 5-FOLD CV SPLITS
#
# All three models use EXACTLY the same folds.
# ======================================================================

cv = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=RANDOM_SEED
)


folds = list(
    cv.split(
        X,
        y
    )
)


print(
    f"\nCreated {N_FOLDS} identical stratified folds."
)


# ======================================================================
# 32. HIGH-SENSITIVITY PARTIAL AUC
#
# Same calculation as baseline script for fair comparison.
# ======================================================================

def high_sensitivity_pauc(
    y_true,
    y_probability,
    min_sensitivity=0.80
):

    fpr, sensitivity, _ = roc_curve(
        y_true,
        y_probability
    )


    specificity = 1 - fpr


    roc_table = pd.DataFrame({

        "Sensitivity":
            sensitivity,

        "Specificity":
            specificity

    })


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
        roc_table["Sensitivity"]
        .to_numpy()
    )


    specificity = (
        roc_table["Specificity"]
        .to_numpy()
    )


    spec_at_min = np.interp(
        min_sensitivity,
        sensitivity,
        specificity
    )


    spec_at_one = np.interp(
        1.0,
        sensitivity,
        specificity
    )


    mask = (
        (sensitivity > min_sensitivity)
        &
        (sensitivity < 1.0)
    )


    sens_region = np.concatenate([

        [min_sensitivity],

        sensitivity[mask],

        [1.0]

    ])


    spec_region = np.concatenate([

        [spec_at_min],

        specificity[mask],

        [spec_at_one]

    ])


    raw_area = np.trapezoid(
        spec_region,
        sens_region
    )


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
# 33. METRIC FUNCTION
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
            labels=[0, 1]
        )
        .ravel()
    )


    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else np.nan
    )


    false_negative_rate = (
        fn / (tp + fn)
        if (tp + fn) > 0
        else np.nan
    )


    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )


    precision = precision_score(
        y_true,
        predicted,
        zero_division=0
    )


    f1 = f1_score(
        y_true,
        predicted,
        zero_division=0
    )


    accuracy = accuracy_score(
        y_true,
        predicted
    )


    balanced_accuracy = (
        balanced_accuracy_score(
            y_true,
            predicted
        )
    )


    auc = roc_auc_score(
        y_true,
        probabilities
    )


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
# 34. RUN 5-FOLD CROSS-VALIDATION
#
# Imputation is performed within the fitted Pipeline.
#
# Therefore:
#
# TRAINING FOLD
#     ↓
# estimate median / most-frequent values
#     ↓
# fit model
#     ↓
# apply same learned preprocessing to validation fold
#
# Validation data are never used to estimate the imputations.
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


    oof_probability = np.full(
        len(X),
        np.nan,
        dtype=float
    )


    for fold_number, (
        train_index,
        validation_index

    ) in enumerate(
        folds,
        start=1
    ):

        print(
            f"{model_name}: "
            f"Fold {fold_number}/{N_FOLDS}"
        )


        X_train = X.iloc[
            train_index
        ]


        y_train = y.iloc[
            train_index
        ]


        X_validation = X.iloc[
            validation_index
        ]


        y_validation = y.iloc[
            validation_index
        ]


        # Fresh independent pipeline

        model = clone(
            base_model
        )


        # --------------------------------------------------------------
        # FIT
        #
        # Imputation is learned ONLY from X_train.
        # --------------------------------------------------------------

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


        if np.isnan(probability).any():

            raise RuntimeError(
                f"{model_name}, fold {fold_number}: "
                "predicted probabilities contain NaN."
            )


        oof_probability[
            validation_index
        ] = probability


        # --------------------------------------------------------------
        # Metrics at default threshold = 0.50
        # --------------------------------------------------------------

        metrics = calculate_metrics(
            y_validation,
            probability,
            threshold=
                CLASSIFICATION_THRESHOLD
        )


        metrics["Model"] = model_name

        metrics["Fold"] = fold_number

        metrics["Validation_N"] = len(
            validation_index
        )


        fold_results.append(
            metrics
        )


    # --------------------------------------------------------------
    # Verify that every observation has an OOF prediction
    # --------------------------------------------------------------

    if np.isnan(
        oof_probability
    ).any():

        raise RuntimeError(
            f"{model_name}: "
            "some observations did not receive an "
            "out-of-fold prediction."
        )


    oof_predictions[
        model_name
    ] = oof_probability


# ======================================================================
# 35. CREATE FOLD-LEVEL RESULTS TABLE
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


print("\n============================================================")
print("5-FOLD IMPUTATION RESULTS")
print("============================================================")


print(
    fold_results
    .round(4)
    .to_string(index=False)
)


# ======================================================================
# 36. MEAN ± SD ACROSS FIVE FOLDS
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

    current = fold_results.loc[
        fold_results["Model"]
        == model_name
    ]


    row = {
        "Model":
            model_name
    }


    for metric in metric_names:

        row[
            f"{metric}_Mean"
        ] = current[
            metric
        ].mean()


        row[
            f"{metric}_SD"
        ] = current[
            metric
        ].std(
            ddof=1
        )


    summary_rows.append(
        row
    )


cv_summary = pd.DataFrame(
    summary_rows
)


print("\n============================================================")
print("5-FOLD IMPUTATION ANALYSIS")
print("MEAN ± STANDARD DEVIATION")
print("============================================================")


for _, row in cv_summary.iterrows():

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
# 37. POOLED OUT-OF-FOLD PERFORMANCE
# ======================================================================

pooled_rows = []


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


    metrics["Model"] = model_name


    pooled_rows.append(
        metrics
    )


pooled_results = pd.DataFrame(
    pooled_rows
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


print("\n============================================================")
print("POOLED OUT-OF-FOLD PERFORMANCE")
print("============================================================")


print(
    pooled_results
    .round(4)
    .to_string(index=False)
)


# ======================================================================
# 38. OUT-OF-FOLD PREDICTION DATASET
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
# 39. ROC CURVES
# ======================================================================

plt.figure(
    figsize=(8, 6)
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


# Random-classification reference line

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
    "5-Fold Cross-Validated ROC Curves\n"
    "Missing-Data Imputation Sensitivity Analysis"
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
# 40. OPTIONAL AUTOMATIC COMPARISON WITH BASELINE
#
# Reads:
# BRFSS2025_5Fold_Model_Comparison.xlsx
#
# If the file/sheet/columns are unavailable, analysis still completes.
# ======================================================================

comparison_results = None


comparison_metrics = [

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


if baseline_results_path.exists():

    try:

        baseline_results = pd.read_excel(
            baseline_results_path,
            sheet_name="Pooled_OOF"
        )


        required_columns = (
            ["Model"]
            + comparison_metrics
        )


        missing_baseline_columns = [
            column
            for column in required_columns
            if column not in baseline_results.columns
        ]


        if missing_baseline_columns:

            print(
                "\nBaseline file found, but expected columns "
                "were not available."
            )

            print(
                "Skipping automatic baseline comparison."
            )


        else:

            baseline_subset = (
                baseline_results[
                    required_columns
                ]
                .copy()
            )


            imputed_subset = (
                pooled_results[
                    required_columns
                ]
                .copy()
            )


            baseline_subset = (
                baseline_subset
                .rename(
                    columns={
                        metric:
                            f"{metric}_Baseline"
                        for metric in comparison_metrics
                    }
                )
            )


            imputed_subset = (
                imputed_subset
                .rename(
                    columns={
                        metric:
                            f"{metric}_Imputed"
                        for metric in comparison_metrics
                    }
                )
            )


            comparison_results = (
                baseline_subset

                .merge(
                    imputed_subset,
                    on="Model",
                    how="inner"
                )
            )


            for metric in comparison_metrics:

                comparison_results[
                    f"{metric}_Delta"
                ] = (
                    comparison_results[
                        f"{metric}_Imputed"
                    ]
                    -
                    comparison_results[
                        f"{metric}_Baseline"
                    ]
                )


            print("\n============================================================")
            print("BASELINE VS IMPUTATION")
            print("============================================================")


            display_columns = [

                "Model",

                "AUC_Baseline",
                "AUC_Imputed",
                "AUC_Delta",

                "Sensitivity_Baseline",
                "Sensitivity_Imputed",
                "Sensitivity_Delta",

                "False_Negative_Rate_Baseline",
                "False_Negative_Rate_Imputed",
                "False_Negative_Rate_Delta",

                "Specificity_Baseline",
                "Specificity_Imputed",
                "Specificity_Delta",

                "F1_Baseline",
                "F1_Imputed",
                "F1_Delta",

                "Balanced_Accuracy_Baseline",
                "Balanced_Accuracy_Imputed",
                "Balanced_Accuracy_Delta"

            ]


            print(
                comparison_results[
                    display_columns
                ]
                .round(4)
                .to_string(index=False)
            )


    except Exception as error:

        print(
            "\nBaseline comparison could not be completed."
        )

        print(
            "The new sensitivity analysis itself was successful."
        )

        print(
            "Baseline comparison error:"
        )

        print(
            error
        )


else:

    print(
        "\nBaseline file not found:"
    )

    print(
        baseline_results_path
    )

    print(
        "The imputation sensitivity analysis will still be saved."
    )


# ======================================================================
# 41. SAVE EVERYTHING TO EXCEL
# ======================================================================

with pd.ExcelWriter(
    output_path,
    engine="openpyxl"
) as writer:


    fold_results.to_excel(
        writer,
        sheet_name="Fold_Results",
        index=False
    )


    cv_summary.to_excel(
        writer,
        sheet_name="CV_Mean_SD",
        index=False
    )


    pooled_results.to_excel(
        writer,
        sheet_name="Pooled_OOF",
        index=False
    )


    missing_summary.to_excel(
        writer,
        sheet_name="Missingness",
        index=False
    )


    sample_comparison.to_excel(
        writer,
        sheet_name="Sample_Size",
        index=False
    )


    oof_data.to_excel(
        writer,
        sheet_name="OOF_Predictions",
        index=False
    )


    if comparison_results is not None:

        comparison_results.to_excel(
            writer,
            sheet_name="Baseline_vs_Imputed",
            index=False
        )


# ======================================================================
# 42. FINAL REPORT
# ======================================================================

print("\n============================================================")
print("SENSITIVITY ANALYSIS 1 COMPLETE")
print("============================================================")


print(
    "\nMissing-data approach:"
)


print(
    "Numeric predictors:"
)

print(
    "Median imputation within each training fold"
)


print(
    "\nCategorical predictors:"
)

print(
    "Most-frequent-category imputation within each training fold"
)


print(
    "\nCross-validation:"
)

print(
    "Stratified 5-fold CV"
)


print(
    "\nClass-imbalance correction:"
)

print(
    "None"
)


print(
    "\nClassification threshold:"
)

print(
    "0.50"
)


print(
    "\nResults saved to:"
)

print(
    output_path
)


print(
    "\nROC plot saved to:"
)

print(
    roc_plot_path
)


print("\n============================================================")
print("MAIN POOLED RESULTS")
print("============================================================")


print(
    pooled_results
    .round(4)
    .to_string(index=False)
)