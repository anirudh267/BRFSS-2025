# ======================================================================
# BRFSS 2025 CAPSTONE
# CLASS-IMBALANCE SENSITIVITY ANALYSIS 3B:
# SMOTENC OVERSAMPLING
#
# Models:
#   1. Logistic Regression
#   2. Random Forest
#   3. Gradient Boosting
#
# Why SMOTENC instead of ordinary SMOTE?
#   The BRFSS model contains BOTH:
#       - categorical predictors
#       - continuous/numeric predictors
#
# Missing-data handling:
#   Numeric:
#       Median imputation WITHIN training fold
#
#   Categorical:
#       Most-frequent-category imputation WITHIN training fold
#
# Class imbalance:
#   SMOTENC applied ONLY to the TRAINING fold
#
#   sampling_strategy = "auto"
#   => minority depression class is oversampled until it equals
#      the majority class within each training fold.
#
# IMPORTANT:
#   NO class weighting
#   NO random oversampling
#   NO undersampling
#   NO threshold optimization
#
# Classification threshold:
#   0.50
#
# Cross-validation:
#   Stratified 5-fold CV
#
# Same folds / predictors / missing-data handling as previous analyses.
#
# INPUT:
# BRFSS2025_AllStates_Analytical_File.xlsx in the project root
#
# OUTPUT:
# BRFSS2025_5Fold_SMOTENC_Sensitivity_Analysis.xlsx
# BRFSS2025_5Fold_SMOTENC_ROC_Curves.png
# ======================================================================


# ======================================================================
# 1. IMPORT PACKAGES
# ======================================================================

import warnings
from collections import Counter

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

from sklearn.model_selection import (
    StratifiedKFold
)

from sklearn.compose import (
    ColumnTransformer
)

from sklearn.preprocessing import OrdinalEncoder

from sklearn.impute import (
    SimpleImputer
)

from sklearn.pipeline import (
    Pipeline as SklearnPipeline
)

from sklearn.linear_model import (
    LogisticRegression
)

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


# ======================================================================
# 2. IMPORT IMBALANCED-LEARN
#
# If this produces an ImportError, run ONCE:
#
# py -m pip install --upgrade imbalanced-learn
#
# Then restart Python.
# ======================================================================

try:

    from imblearn.over_sampling import (
        SMOTENC
    )

    from imblearn.pipeline import (
        Pipeline as ImbPipeline
    )

except ImportError:

    raise ImportError(
        "\nimbalanced-learn is not installed.\n\n"
        "Run this command in Command Prompt:\n\n"
        "py -m pip install --upgrade imbalanced-learn\n\n"
        "Then restart Python and rerun this script."
    )


warnings.filterwarnings("ignore")


# ======================================================================
# 3. ANALYSIS SETTINGS
# ======================================================================

RANDOM_SEED = 2026

N_FOLDS = 5

CLASSIFICATION_THRESHOLD = 0.50

MIN_SENSITIVITY_PAUC = 0.80

SMOTE_K_NEIGHBORS = 5

SMOTE_SAMPLING_STRATEGY = "auto"


# ======================================================================
# 4. FILE PATHS
# ======================================================================

# Previous imputation-only analysis

unweighted_results_path = (
    file_path.parent
    / "BRFSS2025_5Fold_Imputation_Sensitivity_Analysis.xlsx"
)


# Previous class-weighted analysis

weighted_results_path = (
    file_path.parent
    / "BRFSS2025_5Fold_ClassWeight_Sensitivity_Analysis.xlsx"
)


# New SMOTE analysis

output_path = (
    file_path.parent
    / "BRFSS2025_5Fold_SMOTENC_Sensitivity_Analysis.xlsx"
)


roc_plot_path = (
    file_path.parent
    / "BRFSS2025_5Fold_SMOTENC_ROC_Curves.png"
)


# ======================================================================
# 5. READ DATA
# ======================================================================

print("\n============================================================")
print("READING BRFSS 2025 DATA")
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
# 7. RETAIN RESPONDENTS WITH VALID OUTCOME
#
# Predictor missingness is NOT excluded.
# ======================================================================

original_n = len(brfss)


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
    f"\nValid outcome N: {len(brfss):,}"
)


print(
    f"Missing outcome excluded: "
    f"{original_n - len(brfss):,}"
)


# ======================================================================
# 8. OUTCOME DISTRIBUTION
# ======================================================================

outcome_counts = (
    brfss["depression"]
    .value_counts()
    .sort_index()
)


outcome_percent = (
    brfss["depression"]
    .value_counts(normalize=True)
    .sort_index()
    * 100
)


print("\nDepression distribution:")

for outcome_value in [0, 1]:

    print(
        f"Class {outcome_value}: "
        f"{outcome_counts.get(outcome_value, 0):,} "
        f"("
        f"{outcome_percent.get(outcome_value, 0):.2f}%"
        f")"
    )


# ======================================================================
# 9. DEFINE PREDICTORS
#
# Same predictors as previous analyses.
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
# 10. VERIFY VARIABLES EXIST
# ======================================================================

missing_variables = [

    variable

    for variable in predictors

    if variable
    not in brfss.columns

]


if missing_variables:

    raise ValueError(

        "These predictors were not found:\n"

        + ", ".join(
            missing_variables
        )

    )


# ======================================================================
# 11. DEFINE NUMERIC / CATEGORICAL PREDICTORS
# ======================================================================

numeric_predictors = [

    "sleep_hours",
    "physical_health_days"

]


categorical_predictors = [

    variable

    for variable in predictors

    if variable
    not in numeric_predictors

]


print(
    f"\nCategorical predictors: "
    f"{len(categorical_predictors)}"
)

print(
    f"Numeric predictors: "
    f"{len(numeric_predictors)}"
)


# ======================================================================
# 12. CREATE MODEL DATA
# ======================================================================

model_data = (

    brfss[
        ["depression"]
        + predictors
    ]

    .copy()

)


# ======================================================================
# 13. CLEAN CATEGORICAL MISSING VALUES
#
# Important:
# Convert pandas pd.NA to standard np.nan to prevent the sklearn
# SimpleImputer error encountered previously.
# ======================================================================

for variable in categorical_predictors:

    model_data[variable] = (

        model_data[variable]

        .map(
            clean_categorical_value
        )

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
# 15. FORCE ALL CATEGORICAL MISSING VALUES TO np.nan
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
# 16. VERIFY NO pd.NA REMAINS
# ======================================================================

pd_na_columns = []


for variable in categorical_predictors:

    has_pd_na = any(

        value is pd.NA

        for value
        in model_data[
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

        "pd.NA values remain in:\n"

        + ", ".join(
            pd_na_columns
        )

    )


print(
    "\nMissing-value format check: PASSED"
)


# ======================================================================
# 17. CHECK FOR COMPLETELY MISSING VARIABLES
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

        "These predictors are completely missing:\n"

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
# 20. PRE-SMOTE IMPUTATION + ORDINAL ENCODING
#
# Why ordinal encode BEFORE SMOTENC?
#
# SMOTENC needs to know which features are categorical.
# We first:
#
#   Categorical:
#       most-frequent imputation
#       then ordinal encoding
#
#   Numeric:
#       median imputation
#
# The categorical variables are placed FIRST in the transformed matrix.
#
# This preprocessing happens separately inside each training fold.
# ======================================================================

categorical_pre_smote = SklearnPipeline(

    steps=[

        (
            "imputer",

            SimpleImputer(
                missing_values=np.nan,
                strategy="most_frequent"
            )

        ),

        (
            "ordinal_encoder",

            OrdinalEncoder(

                handle_unknown=
                    "use_encoded_value",

                unknown_value=-1,

                dtype=np.float32

            )

        )

    ]

)


numeric_pre_smote = SklearnPipeline(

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


pre_smote_processor = ColumnTransformer(

    transformers=[

        (
            "categorical",

            categorical_pre_smote,

            categorical_predictors

        ),

        (
            "numeric",

            numeric_pre_smote,

            numeric_predictors

        )

    ],

    remainder="drop",

    verbose_feature_names_out=False

)


# ======================================================================
# 21. FEATURE INDICES AFTER PREPROCESSING
#
# Transformed matrix ordering:
#
# 0 ... number of categorical predictors - 1
#       = categorical predictors
#
# remaining columns
#       = numeric predictors
# ======================================================================

categorical_indices = list(

    range(
        len(
            categorical_predictors
        )
    )

)


numeric_indices = list(

    range(

        len(
            categorical_predictors
        ),

        len(
            categorical_predictors
        )
        +
        len(
            numeric_predictors
        )

    )

)


print(
    "\nCategorical SMOTENC indices:"
)

print(
    categorical_indices
)


print(
    "\nNumeric indices:"
)

print(
    numeric_indices
)


# ======================================================================
# 22. DEFINE SMOTENC
#
# "auto":
# minority class is synthesized until it reaches the size of
# the majority class IN EACH TRAINING FOLD.
#
# k_neighbors = 5:
# default neighborhood size for synthetic minority examples.
# ======================================================================

smote_nc = SMOTENC(

    categorical_features=
        categorical_indices,

    sampling_strategy=
        SMOTE_SAMPLING_STRATEGY,

    random_state=
        RANDOM_SEED,

    k_neighbors=
        SMOTE_K_NEIGHBORS

)


# ======================================================================
# 23. POST-SMOTE ONE-HOT ENCODER
#
# Logistic regression and Random Forest use one-hot encoded
# categorical predictors after SMOTENC.
#
# Gradient Boosting keeps the categorical variables in ordinal form
# because HistGradientBoostingClassifier can treat the specified
# indices as categorical.
# ======================================================================




post_smote_onehot = ColumnTransformer(

    transformers=[

        (
            "categorical",

            make_onehot_encoder(),

            categorical_indices

        ),

        (
            "numeric",

            "passthrough",

            numeric_indices

        )

    ],

    remainder="drop",

    sparse_threshold=1.0

)


# ======================================================================
# 24. LOGISTIC REGRESSION + SMOTENC
#
# NO class_weight here.
# ======================================================================

logistic_model = ImbPipeline(

    steps=[

        (
            "preprocess",

            pre_smote_processor

        ),

        (
            "smote",

            smote_nc

        ),

        (
            "postprocess",

            post_smote_onehot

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


# ======================================================================
# 25. RANDOM FOREST + SMOTENC
#
# NO class_weight here.
# ======================================================================

random_forest_model = ImbPipeline(

    steps=[

        (
            "preprocess",

            pre_smote_processor

        ),

        (
            "smote",

            smote_nc

        ),

        (
            "postprocess",

            post_smote_onehot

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


# ======================================================================
# 26. GRADIENT BOOSTING + SMOTENC
#
# NO class_weight here.
#
# HistGradientBoostingClassifier receives ordinal-coded categorical
# features and is told explicitly which feature indices are categorical.
# ======================================================================

gradient_boosting_model = ImbPipeline(

    steps=[

        (
            "preprocess",

            pre_smote_processor

        ),

        (
            "smote",

            smote_nc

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
# 27. STORE MODELS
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
# 28. CREATE SAME STRATIFIED 5 FOLDS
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
# 29. HIGH-SENSITIVITY PARTIAL AUC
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


    specificity_at_min = np.interp(

        min_sensitivity,

        sensitivity,

        specificity

    )


    specificity_at_one = np.interp(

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
            specificity_at_min
        ],

        specificity[
            mask
        ],

        [
            specificity_at_one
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
# 30. METRIC FUNCTION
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
# 31. RUN 5-FOLD CROSS-VALIDATION
#
# Very important:
#
# TRAINING FOLD:
#
#   missing-value imputation
#       ↓
#   categorical encoding
#       ↓
#   SMOTENC
#       ↓
#   balanced synthetic TRAINING set
#       ↓
#   fit model
#
#
# VALIDATION FOLD:
#
#   imputation/encoding learned from training fold
#       ↓
#   NO SMOTE
#       ↓
#   model prediction
#
# Thus validation prevalence remains natural.
# ======================================================================

fold_results = []

smote_balance_records = []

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
        # Original training-fold distribution
        # ----------------------------------------------------------

        before_counts = Counter(
            y_train
        )


        # ----------------------------------------------------------
        # Clone entire pipeline
        # ----------------------------------------------------------

        model = clone(
            base_model
        )


        # ----------------------------------------------------------
        # FIT
        #
        # SMOTENC is activated ONLY during fit().
        #
        # It does NOT modify X_validation.
        # ----------------------------------------------------------

        model.fit(

            X_train,

            y_train

        )


        # ----------------------------------------------------------
        # Record how many synthetic cases SMOTENC generated
        # ----------------------------------------------------------

        fitted_smote = (
            model.named_steps[
                "smote"
            ]
        )


        sampling_plan = (
            fitted_smote
            .sampling_strategy_
        )


        after_counts = {
            0:
                int(
                    before_counts.get(
                        0,
                        0
                    )
                ),

            1:
                int(
                    before_counts.get(
                        1,
                        0
                    )
                )
        }


        for class_value, number_generated in sampling_plan.items():

            after_counts[
                int(class_value)
            ] = (

                after_counts.get(
                    int(class_value),
                    0
                )

                +

                int(
                    number_generated
                )

            )


        # Save this only once per fold to avoid duplicate records
        # across the three models.

        if model_name == "Logistic Regression":

            smote_balance_records.append({

                "Fold":
                    fold_number,

                "Training_N_Before_SMOTE":
                    len(
                        y_train
                    ),

                "No_Depression_Before":
                    int(
                        before_counts.get(
                            0,
                            0
                        )
                    ),

                "Depression_Before":
                    int(
                        before_counts.get(
                            1,
                            0
                        )
                    ),

                "Synthetic_Depression_Added":
                    int(
                        sampling_plan.get(
                            1,
                            0
                        )
                    ),

                "No_Depression_After":
                    int(
                        after_counts.get(
                            0,
                            0
                        )
                    ),

                "Depression_After":
                    int(
                        after_counts.get(
                            1,
                            0
                        )
                    ),

                "Training_N_After_SMOTE":
                    int(
                        sum(
                            after_counts.values()
                        )
                    )

            })


        # ----------------------------------------------------------
        # PREDICT ON ORIGINAL / UNBALANCED VALIDATION FOLD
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
                "NaN predicted probabilities detected."

            )


        oof_probability[
            validation_index
        ] = probability


        # ----------------------------------------------------------
        # Calculate validation metrics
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
    # Verify every respondent received an OOF prediction
    # --------------------------------------------------------------

    if np.isnan(
        oof_probability
    ).any():

        raise RuntimeError(

            f"{model_name}: "
            "some observations did not receive "
            "an out-of-fold prediction."

        )


    oof_predictions[
        model_name
    ] = oof_probability


# ======================================================================
# 32. SMOTE SAMPLE-SIZE TABLE
# ======================================================================

smote_balance = pd.DataFrame(
    smote_balance_records
)


print("\n============================================================")
print("TRAINING-FOLD CLASS DISTRIBUTION BEFORE / AFTER SMOTENC")
print("============================================================")


print(

    smote_balance

    .to_string(
        index=False
    )

)


# ======================================================================
# 33. FOLD-LEVEL RESULTS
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
print("SMOTENC 5-FOLD RESULTS")
print("============================================================")


print(

    fold_results

    .round(4)

    .to_string(
        index=False
    )

)


# ======================================================================
# 34. MEAN ± SD ACROSS FOLDS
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
        ] = (
            current[
                metric
            ]
            .mean()
        )


        row[
            f"{metric}_SD"
        ] = (
            current[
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


print("\n============================================================")
print("SMOTENC 5-FOLD SUMMARY")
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
# 35. POOLED OUT-OF-FOLD PERFORMANCE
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
print("POOLED SMOTENC PERFORMANCE")
print("============================================================")


print(

    pooled_results

    .round(4)

    .to_string(
        index=False
    )

)


# ======================================================================
# 36. CREATE OUT-OF-FOLD PREDICTIONS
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
# 37. ROC CURVES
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
    "SMOTENC Class-Imbalance Sensitivity Analysis"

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
# 38. COMPARISON METRICS
# ======================================================================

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


# ======================================================================
# 39. FUNCTION TO READ PREVIOUS POOLED RESULTS
# ======================================================================

def read_previous_results(
    path,
    method_name
):

    if not path.exists():

        print(
            f"\n{method_name} results file not found:"
        )

        print(
            path
        )

        return None


    try:

        previous = pd.read_excel(

            path,

            sheet_name=
                "Pooled_OOF"

        )


        required = (
            ["Model"]
            + comparison_metrics
        )


        missing = [

            column

            for column in required

            if column
            not in previous.columns

        ]


        if missing:

            print(
                f"\n{method_name} file found, "
                "but required columns are missing:"
            )

            print(
                missing
            )

            return None


        previous = (
            previous[
                required
            ]
            .copy()
        )


        previous = previous.rename(

            columns={

                metric:

                    f"{metric}_{method_name}"

                for metric
                in comparison_metrics

            }

        )


        return previous


    except Exception as error:

        print(
            f"\nCould not read {method_name} results."
        )

        print(
            error
        )

        return None


# ======================================================================
# 40. BUILD SMOTE COMPARISON TABLE
# ======================================================================

smote_comparison = (

    pooled_results[
        ["Model"]
        + comparison_metrics
    ]

    .copy()

)


smote_comparison = (
    smote_comparison
    .rename(

        columns={

            metric:

                f"{metric}_SMOTENC"

            for metric
            in comparison_metrics

        }

    )
)


# ======================================================================
# 41. READ UNWEIGHTED IMPUTATION RESULTS
# ======================================================================

unweighted_comparison = read_previous_results(

    unweighted_results_path,

    "Unweighted"

)


# ======================================================================
# 42. READ CLASS-WEIGHTED RESULTS
# ======================================================================

weighted_comparison = read_previous_results(

    weighted_results_path,

    "ClassWeighted"

)


# ======================================================================
# 43. MERGE ALL AVAILABLE METHODS
# ======================================================================

all_methods_comparison = (
    smote_comparison
    .copy()
)


if unweighted_comparison is not None:

    all_methods_comparison = (

        unweighted_comparison

        .merge(

            all_methods_comparison,

            on="Model",

            how="inner"

        )

    )


if weighted_comparison is not None:

    all_methods_comparison = (

        all_methods_comparison

        .merge(

            weighted_comparison,

            on="Model",

            how="inner"

        )

    )


# ======================================================================
# 44. CALCULATE SMOTENC DELTAS VS UNWEIGHTED
# ======================================================================

if unweighted_comparison is not None:

    for metric in comparison_metrics:

        all_methods_comparison[

            f"{metric}_SMOTENC_Delta_vs_Unweighted"

        ] = (

            all_methods_comparison[
                f"{metric}_SMOTENC"
            ]

            -

            all_methods_comparison[
                f"{metric}_Unweighted"
            ]

        )


# ======================================================================
# 45. PRINT MAIN COMPARISON
# ======================================================================

print("\n============================================================")
print("CLASS-IMBALANCE METHOD COMPARISON")
print("============================================================")


display_columns = [
    "Model"
]


for column in [

    "AUC_Unweighted",
    "AUC_ClassWeighted",
    "AUC_SMOTENC",

    "Sensitivity_Unweighted",
    "Sensitivity_ClassWeighted",
    "Sensitivity_SMOTENC",

    "False_Negative_Rate_Unweighted",
    "False_Negative_Rate_ClassWeighted",
    "False_Negative_Rate_SMOTENC",

    "Specificity_Unweighted",
    "Specificity_ClassWeighted",
    "Specificity_SMOTENC",

    "F1_Unweighted",
    "F1_ClassWeighted",
    "F1_SMOTENC",

    "Balanced_Accuracy_Unweighted",
    "Balanced_Accuracy_ClassWeighted",
    "Balanced_Accuracy_SMOTENC"

]:

    if column in all_methods_comparison.columns:

        display_columns.append(
            column
        )


print(

    all_methods_comparison[
        display_columns
    ]

    .round(4)

    .to_string(
        index=False
    )

)


# ======================================================================
# 46. SAVE RESULTS TO EXCEL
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


    smote_balance.to_excel(

        writer,

        sheet_name=
            "SMOTE_Class_Balance",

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


    all_methods_comparison.to_excel(

        writer,

        sheet_name=
            "All_Methods_Comparison",

        index=False

    )


# ======================================================================
# 47. FINAL SUMMARY
# ======================================================================

print("\n============================================================")
print("SMOTENC SENSITIVITY ANALYSIS COMPLETE")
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
    "\nClass imbalance method:"
)

print(
    "SMOTENC"
)


print(
    "\nSMOTENC sampling strategy:"
)

print(
    SMOTE_SAMPLING_STRATEGY
)


print(
    "\nSMOTENC k-neighbors:"
)

print(
    SMOTE_K_NEIGHBORS
)


print(
    "\nClass weighting:"
)

print(
    "NONE"
)


print(
    "\nCross-validation:"
)

print(
    "Stratified 5-fold CV"
)


print(
    "\nClassification threshold:"
)

print(
    CLASSIFICATION_THRESHOLD
)


print(
    "\nIMPORTANT:"
)

print(
    "SMOTENC was applied ONLY to training folds."
)

print(
    "Validation folds retained their natural class distribution."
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
print("MAIN SMOTENC POOLED RESULTS")
print("============================================================")


print(

    pooled_results

    .round(4)

    .to_string(
        index=False
    )
)