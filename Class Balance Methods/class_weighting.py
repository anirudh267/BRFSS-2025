# ======================================================================
# BRFSS 2025 CAPSTONE
# CLASS-IMBALANCE SENSITIVITY ANALYSIS 3A:
# BALANCED CLASS WEIGHTING
#
# Models:
#   1. Logistic Regression
#   2. Random Forest
#   3. Gradient Boosting
#
# MISSING DATA:
#   Numeric predictors:
#       Median imputation within each training fold
#
#   Categorical predictors:
#       Most-frequent-category imputation within each training fold
#
# CLASS IMBALANCE:
#   class_weight = "balanced"
#
# CROSS-VALIDATION:
#   Stratified 5-fold CV
#
# IMPORTANT:
#   - NO SMOTE
#   - NO random oversampling
#   - NO undersampling
#   - NO threshold optimization
#   - Default classification threshold = 0.50
#
# This analysis should primarily be compared against:
#
#   BRFSS2025_5Fold_Imputation_Sensitivity_Analysis.xlsx
#
# because that analysis uses the same missing-data strategy but
# WITHOUT class weighting.
#
# Primary metrics:
#   Sensitivity
#   False-Negative Rate
#
# Secondary metrics:
#   AUC
#   Specificity
#   Precision
#   F1
#   Accuracy
#   Balanced Accuracy
#   High-sensitivity partial AUC
# ======================================================================


# ======================================================================
# 1. IMPORT PACKAGES
# ======================================================================

import warnings
import inspect

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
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

from sklearn.utils.class_weight import compute_class_weight


warnings.filterwarnings("ignore")


# ======================================================================
# 2. SETTINGS
# ======================================================================

RANDOM_SEED = 2026

N_FOLDS = 5

CLASSIFICATION_THRESHOLD = 0.50

MIN_SENSITIVITY_PAUC = 0.80


# ======================================================================
# 3. CHECK SCIKIT-LEARN VERSION / CLASS-WEIGHT SUPPORT
# ======================================================================

print("\nScikit-learn version:", sklearn.__version__)


if (
    "class_weight"
    not in
    inspect.signature(
        HistGradientBoostingClassifier
    ).parameters
):

    raise RuntimeError(
        "\nYour scikit-learn version does not support "
        "class_weight in HistGradientBoostingClassifier.\n"
        "Please update scikit-learn before running this analysis:\n\n"
        "pip install --upgrade scikit-learn"
    )


# ======================================================================
# 4. FILE PATHS
# ======================================================================

# Previous UNWEIGHTED imputation sensitivity analysis

unweighted_results_path = (
    file_path.parent
    / "BRFSS2025_5Fold_Imputation_Sensitivity_Analysis.xlsx"
)


# New class-weighted results

output_path = (
    file_path.parent
    / "BRFSS2025_5Fold_ClassWeight_Sensitivity_Analysis.xlsx"
)


roc_plot_path = (
    file_path.parent
    / "BRFSS2025_5Fold_ClassWeight_ROC_Curves.png"
)


# ======================================================================
# 5. READ DATA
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
# 6. CLEAN DEPRESSION OUTCOME
# ======================================================================

brfss["depression"] = (
    brfss["depression"]
    .apply(clean_depression)
)


# ======================================================================
# 7. EXCLUDE ONLY MISSING OUTCOME
#
# Predictor missing values are retained for imputation.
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
# 8. OUTCOME DISTRIBUTION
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
# 9. DEFINE PREDICTORS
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
# 10. CHECK PREDICTORS
# ======================================================================

missing_variables = [
    variable
    for variable in predictors
    if variable not in brfss.columns
]


if missing_variables:

    raise ValueError(
        "These predictors are missing:\n"
        + ", ".join(missing_variables)
    )


# ======================================================================
# 11. DEFINE NUMERIC / CATEGORICAL VARIABLES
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
# 12. CREATE MODEL DATASET
# ======================================================================

model_data = (
    brfss[
        ["depression"] + predictors
    ]
    .copy()
)


# ======================================================================
# 13. ROBUST CATEGORICAL CLEANING
#
# All missing categorical values are converted to ordinary np.nan.
# ======================================================================

for variable in categorical_predictors:

    model_data[variable] = (
        model_data[variable]
        .map(clean_categorical_value)
        .astype(object)
    )


# ======================================================================
# 14. CLEAN NUMERIC VARIABLES
# ======================================================================

for variable in numeric_predictors:

    model_data[variable] = pd.to_numeric(
        model_data[variable],
        errors="coerce"
    )


# ======================================================================
# 15. FORCE CATEGORICAL MISSING VALUES TO np.nan
# ======================================================================

for variable in categorical_predictors:

    model_data[variable] = np.array(

        [
            np.nan
            if pd.isna(value)
            else value

            for value
            in model_data[
                variable
            ].to_numpy(
                dtype=object
            )
        ],

        dtype=object
    )


# ======================================================================
# 16. VERIFY pd.NA IS GONE
# ======================================================================

pd_na_columns = []


for variable in categorical_predictors:

    has_pd_na = any(

        value is pd.NA

        for value in
        model_data[
            variable
        ].to_numpy(
            dtype=object
        )
    )


    if has_pd_na:

        pd_na_columns.append(
            variable
        )


if pd_na_columns:

    raise RuntimeError(

        "pd.NA remains in:\n"

        + ", ".join(
            pd_na_columns
        )
    )


print(
    "\nMissing-value format check: PASSED"
)


# ======================================================================
# 17. CHECK FOR COMPLETELY MISSING FEATURES
# ======================================================================

completely_missing = [

    variable

    for variable in predictors

    if model_data[
        variable
    ].isna().all()
]


if completely_missing:

    raise ValueError(

        "These predictors are entirely missing:\n"

        + ", ".join(
            completely_missing
        )
    )


# ======================================================================
# 18. MISSINGNESS SUMMARY
# ======================================================================

missing_summary = pd.DataFrame({

    "Variable":
        predictors,

    "Missing_N":
        model_data[
            predictors
        ]
        .isna()
        .sum()
        .values,

    "Missing_Percent":
        (
            model_data[
                predictors
            ]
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

    .reset_index(
        drop=True
    )
)


print("\n============================================================")
print("MISSINGNESS")
print("============================================================")


print(
    missing_summary
    .round(2)
    .to_string(
        index=False
    )
)


# ======================================================================
# 19. DEFINE X AND y
# ======================================================================

X = (
    model_data[
        predictors
    ]
    .copy()
    .reset_index(
        drop=True
    )
)


y = (
    model_data[
        "depression"
    ]
    .astype(int)
    .reset_index(
        drop=True
    )
)


# ======================================================================
# 20. ONE-HOT ENCODER COMPATIBILITY
#
# The shared factory is imported from brfss_common and used below.
# ======================================================================

# ======================================================================
# 21. NUMERIC IMPUTATION
#
# Learned from TRAINING fold only.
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
# 22. CATEGORICAL PREPROCESSING:
# LOGISTIC + RANDOM FOREST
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
# 23. CATEGORICAL PREPROCESSING:
# GRADIENT BOOSTING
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
# 24. CATEGORICAL INDICES FOR HISTGRADIENTBOOSTING
# ======================================================================

categorical_indices = list(
    range(
        len(
            categorical_predictors
        )
    )
)


# ======================================================================
# 25. CLASS-WEIGHTED LOGISTIC REGRESSION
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

                class_weight="balanced",

                random_state=
                    RANDOM_SEED

            )
        )

    ]

)


# ======================================================================
# 26. CLASS-WEIGHTED RANDOM FOREST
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

                class_weight="balanced",

                random_state=
                    RANDOM_SEED,

                n_jobs=-1

            )

        )

    ]

)


# ======================================================================
# 27. CLASS-WEIGHTED GRADIENT BOOSTING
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

                categorical_features=
                    categorical_indices,

                class_weight="balanced",

                random_state=
                    RANDOM_SEED

            )

        )

    ]

)


# ======================================================================
# 28. STORE MODELS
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
# 29. CREATE EXACT SAME 5 STRATIFIED FOLDS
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


print(
    f"\nCreated {N_FOLDS} stratified folds."
)


# ======================================================================
# 30. CALCULATE ACTUAL BALANCED CLASS WEIGHTS PER FOLD
#
# This is for documentation only.
# Models calculate these automatically.
# ======================================================================

class_weight_records = []


for fold_number, (
    train_index,
    validation_index

) in enumerate(
    folds,
    start=1
):

    y_train = y.iloc[
        train_index
    ]


    weights = compute_class_weight(

        class_weight="balanced",

        classes=np.array(
            [0, 1]
        ),

        y=y_train

    )


    class_weight_records.append({

        "Fold":
            fold_number,

        "No_Depression_Weight":
            weights[0],

        "Depression_Weight":
            weights[1],

        "Training_N":
            len(
                train_index
            ),

        "Depression_N":
            int(
                y_train.sum()
            ),

        "No_Depression_N":
            int(
                len(y_train)
                - y_train.sum()
            )

    })


class_weight_table = pd.DataFrame(
    class_weight_records
)


print("\n============================================================")
print("CLASS WEIGHTS BY TRAINING FOLD")
print("============================================================")


print(
    class_weight_table
    .round(4)
    .to_string(
        index=False
    )
)


# ======================================================================
# 31. HIGH-SENSITIVITY PARTIAL AUC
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


    specificity = (
        1
        - fpr
    )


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


    sensitivity_region = np.concatenate([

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


    specificity_region = np.concatenate([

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


    raw_area = np.trapezoid(

        specificity_region,

        sensitivity_region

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
# 32. PERFORMANCE METRICS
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
# 33. RUN CLASS-WEIGHTED 5-FOLD CROSS-VALIDATION
#
# Each pipeline performs:
#
# Training fold
#     ↓
# imputation
#     ↓
# encoding
#     ↓
# balanced class weighting
#     ↓
# model fitting
#     ↓
# prediction on validation fold
#
# All 3 models use the SAME 5 folds.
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

            f"Fold "
            f"{fold_number}/"
            f"{N_FOLDS}"

        )


        # ----------------------------------------------------------
        # TRAINING DATA
        # ----------------------------------------------------------

        X_train = X.iloc[
            train_index
        ]


        y_train = y.iloc[
            train_index
        ]


        # ----------------------------------------------------------
        # VALIDATION DATA
        # ----------------------------------------------------------

        X_validation = X.iloc[
            validation_index
        ]


        y_validation = y.iloc[
            validation_index
        ]


        # ----------------------------------------------------------
        # Fresh model
        # ----------------------------------------------------------

        model = clone(
            base_model
        )


        # ----------------------------------------------------------
        # Fit model
        #
        # Imputation + weighting happen using training fold only.
        # ----------------------------------------------------------

        model.fit(

            X_train,

            y_train

        )


        # ----------------------------------------------------------
        # Predicted probability of depression
        # ----------------------------------------------------------

        probability = (

            model

            .predict_proba(
                X_validation
            )

            [:, 1]

        )


        if np.isnan(
            probability
        ).any():

            raise RuntimeError(

                f"{model_name}, "
                f"fold {fold_number}: "
                "NaN probabilities detected."

            )


        oof_probability[
            validation_index
        ] = probability


        # ----------------------------------------------------------
        # Metrics at threshold = 0.50
        # ----------------------------------------------------------

        metrics = calculate_metrics(

            y_validation,

            probability,

            threshold=
                CLASSIFICATION_THRESHOLD

        )


        metrics[
            "Model"
        ] = model_name


        metrics[
            "Fold"
        ] = fold_number


        metrics[
            "Validation_N"
        ] = len(
            validation_index
        )


        fold_results.append(
            metrics
        )


    # --------------------------------------------------------------
    # Ensure every subject received OOF prediction
    # --------------------------------------------------------------

    if np.isnan(
        oof_probability
    ).any():

        raise RuntimeError(

            f"{model_name}: "
            "missing out-of-fold predictions."

        )


    oof_predictions[
        model_name
    ] = oof_probability


# ======================================================================
# 34. FOLD-LEVEL RESULTS
# ======================================================================

fold_results = pd.DataFrame(
    fold_results
)


column_order = [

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
    column_order
]


print("\n============================================================")
print("CLASS-WEIGHTED 5-FOLD RESULTS")
print("============================================================")


print(

    fold_results

    .round(4)

    .to_string(
        index=False
    )

)


# ======================================================================
# 35. MEAN ± SD ACROSS 5 FOLDS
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

        fold_results[
            "Model"
        ]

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
print("CLASS-WEIGHTED 5-FOLD SUMMARY")
print("MEAN ± SD")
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
# 36. POOLED OUT-OF-FOLD RESULTS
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


    metrics[
        "Model"
    ] = model_name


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
print("POOLED CLASS-WEIGHTED PERFORMANCE")
print("============================================================")


print(

    pooled_results

    .round(4)

    .to_string(
        index=False
    )

)


# ======================================================================
# 37. OUT-OF-FOLD PREDICTION DATA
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
# 38. ROC CURVES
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

    "Balanced Class-Weight Sensitivity Analysis"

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
# 39. COMPARE WITH UNWEIGHTED IMPUTATION ANALYSIS
#
# This is the KEY comparison.
#
# Difference between the analyses:
#
# Previous:
#   imputation + NO class weighting
#
# Current:
#   same imputation + BALANCED class weighting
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


if unweighted_results_path.exists():

    try:

        unweighted_results = pd.read_excel(

            unweighted_results_path,

            sheet_name=
                "Pooled_OOF"

        )


        required_columns = (

            [
                "Model"
            ]

            + comparison_metrics

        )


        missing_columns = [

            column

            for column
            in required_columns

            if column
            not in
            unweighted_results.columns

        ]


        if missing_columns:

            print(
                "\nPrevious imputation file found, "
                "but required columns are missing."
            )

            print(
                "Automatic comparison skipped."
            )


        else:

            unweighted_subset = (

                unweighted_results[
                    required_columns
                ]

                .copy()

            )


            weighted_subset = (

                pooled_results[
                    required_columns
                ]

                .copy()

            )


            unweighted_subset = (

                unweighted_subset

                .rename(

                    columns={

                        metric:

                            f"{metric}_Unweighted"

                        for metric
                        in comparison_metrics

                    }

                )

            )


            weighted_subset = (

                weighted_subset

                .rename(

                    columns={

                        metric:

                            f"{metric}_ClassWeighted"

                        for metric
                        in comparison_metrics

                    }

                )

            )


            comparison_results = (

                unweighted_subset

                .merge(

                    weighted_subset,

                    on="Model",

                    how="inner"

                )

            )


            # ------------------------------------------------------
            # Calculate change due to class weighting
            # ------------------------------------------------------

            for metric in comparison_metrics:

                comparison_results[

                    f"{metric}_Delta"

                ] = (

                    comparison_results[

                        f"{metric}_ClassWeighted"

                    ]

                    -

                    comparison_results[

                        f"{metric}_Unweighted"

                    ]

                )


            print("\n============================================================")
            print("UNWEIGHTED vs CLASS-WEIGHTED")
            print("============================================================")


            display_columns = [

                "Model",

                "AUC_Unweighted",
                "AUC_ClassWeighted",
                "AUC_Delta",

                "Sensitivity_Unweighted",
                "Sensitivity_ClassWeighted",
                "Sensitivity_Delta",

                "False_Negative_Rate_Unweighted",
                "False_Negative_Rate_ClassWeighted",
                "False_Negative_Rate_Delta",

                "Specificity_Unweighted",
                "Specificity_ClassWeighted",
                "Specificity_Delta",

                "F1_Unweighted",
                "F1_ClassWeighted",
                "F1_Delta",

                "Balanced_Accuracy_Unweighted",
                "Balanced_Accuracy_ClassWeighted",
                "Balanced_Accuracy_Delta"

            ]


            print(

                comparison_results[

                    display_columns

                ]

                .round(4)

                .to_string(
                    index=False
                )

            )


    except Exception as error:

        print(
            "\nAutomatic comparison could not be completed."
        )

        print(
            "The class-weight analysis itself still completed."
        )

        print(
            "\nComparison error:"
        )

        print(
            error
        )


else:

    print(
        "\nPrevious unweighted imputation file not found:"
    )

    print(
        unweighted_results_path
    )

    print(
        "Class-weight analysis will still be saved."
    )


# ======================================================================
# 40. SAVE RESULTS TO EXCEL
# ======================================================================

with pd.ExcelWriter(

    output_path,

    engine="openpyxl"

) as writer:


    fold_results.to_excel(

        writer,

        sheet_name=
            "Fold_Results",

        index=False

    )


    cv_summary.to_excel(

        writer,

        sheet_name=
            "CV_Mean_SD",

        index=False

    )


    pooled_results.to_excel(

        writer,

        sheet_name=
            "Pooled_OOF",

        index=False

    )


    class_weight_table.to_excel(

        writer,

        sheet_name=
            "Class_Weights",

        index=False

    )


    missing_summary.to_excel(

        writer,

        sheet_name=
            "Missingness",

        index=False

    )


    oof_data.to_excel(

        writer,

        sheet_name=
            "OOF_Predictions",

        index=False

    )


    if comparison_results is not None:

        comparison_results.to_excel(

            writer,

            sheet_name=
                "Unweighted_vs_Weighted",

            index=False

        )


# ======================================================================
# 41. FINAL SUMMARY
# ======================================================================

print("\n============================================================")
print("CLASS-WEIGHT SENSITIVITY ANALYSIS COMPLETE")
print("============================================================")


print(
    "\nMissing-data handling:"
)

print(
    "Numeric = training-fold median imputation"
)

print(
    "Categorical = training-fold most-frequent imputation"
)


print(
    "\nClass imbalance:"
)

print(
    'class_weight = "balanced"'
)


print(
    "\nCross-validation:"
)

print(
    "Stratified 5-fold CV"
)


print(
    "\nThreshold:"
)

print(
    "0.50"
)


print(
    "\nNo SMOTE / oversampling / undersampling used."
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
print("MAIN CLASS-WEIGHTED POOLED RESULTS")
print("============================================================")


print(

    pooled_results

    .round(4)

    .to_string(
        index=False
    )
)