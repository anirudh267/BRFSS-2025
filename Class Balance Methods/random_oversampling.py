# ======================================================================
# BRFSS 2025 CAPSTONE
# SENSITIVITY ANALYSIS 3C: RANDOM OVERSAMPLING
#
# Models:
#   1. Logistic Regression
#   2. Random Forest
#   3. Gradient Boosting
#
# Missing data:
#   Numeric: Median imputation
#   Categorical: Most-frequent-category imputation
#
# Class imbalance:
#   Random oversampling within training folds only
#   Minority-to-majority ratio = 1:1
#
# Cross-validation:
#   Stratified 5-fold CV
#
# Classification threshold:
#   0.50
#
# NO class weighting
# NO SMOTE / SMOTENC
# NO undersampling
# NO threshold optimization
#
# Outputs:
#   Excel workbook containing all performance metrics
#   ROC curves
#   AUC comparison bar plot
#   Comparison with previous imbalance-handling methods
# ======================================================================


# ======================================================================
# 1. IMPORT PACKAGES
# ======================================================================

import gc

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

from imblearn.over_sampling import RandomOverSampler


# ======================================================================
# 2. ANALYSIS SETTINGS
# ======================================================================

RANDOM_SEED = 2026
N_FOLDS = 5

CLASSIFICATION_THRESHOLD = 0.50
MIN_SENSITIVITY_PAUC = 0.80

# Minority class will be increased to match majority class
SAMPLING_STRATEGY = "auto"

# Random forest CPU parallelization
# Change to 2 or 4 if memory usage is too high
RF_N_JOBS = -1

print("Scikit-learn version:", sklearn.__version__)


# ======================================================================
# 3. FILE PATHS
# ======================================================================

output_directory = file_path.parent

# Previous imputation-only models
unweighted_results_path = (
    output_directory
    / "BRFSS2025_5Fold_Imputation_Sensitivity_Analysis.xlsx"
)

# Previous class-weighted models
weighted_results_path = (
    output_directory
    / "BRFSS2025_5Fold_ClassWeight_Sensitivity_Analysis.xlsx"
)

# Previous SMOTENC models
smotenc_results_path = (
    output_directory
    / "BRFSS2025_5Fold_SMOTENC_Sensitivity_Analysis.xlsx"
)

# New random oversampling results
output_path = (
    output_directory
    / "BRFSS2025_5Fold_RandomOversampling_Sensitivity_Analysis.xlsx"
)

roc_plot_path = (
    output_directory
    / "BRFSS2025_5Fold_RandomOversampling_ROC_Curves.png"
)

auc_plot_path = (
    output_directory
    / "BRFSS2025_All_Imbalance_Methods_AUC_Comparison.png"
)

if not file_path.exists():
    raise FileNotFoundError(f"Input file not found:\n{file_path}")


# ======================================================================
# 4. READ BRFSS DATA
# ======================================================================

print("\n============================================================")
print("READING BRFSS 2025 DATA")
print("============================================================")

brfss = pd.read_excel(
    file_path,
    sheet_name="Analytical_Data"
)

print(f"Original rows: {len(brfss):,}")
print(f"Original columns: {brfss.shape[1]:,}")


# ======================================================================
# 5. CLEAN DEPRESSION OUTCOME
# ======================================================================

brfss["depression"] = (
    brfss["depression"]
    .apply(clean_depression)
)


# ======================================================================
# 6. RETAIN RESPONDENTS WITH VALID OUTCOME
#
# Predictor missingness is retained for imputation.
# ======================================================================

original_n = len(brfss)

brfss = brfss.loc[
    brfss["depression"].notna()
].copy()

brfss["depression"] = (
    brfss["depression"].astype(np.int8)
)

print(f"\nValid outcome N: {len(brfss):,}")

print(
    f"Missing outcome excluded: "
    f"{original_n - len(brfss):,}"
)

print("\nDepression outcome counts:")

print(
    brfss["depression"]
    .value_counts()
    .sort_index()
)

print("\nDepression outcome percentages:")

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
# Exactly the same predictors as previous sensitivity analyses.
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

    # Socioeconomic characteristics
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
# 8. VERIFY PREDICTORS
# ======================================================================

missing_variables = [
    variable
    for variable in predictors
    if variable not in brfss.columns
]

if missing_variables:

    raise ValueError(
        "The following predictors are missing:\n"
        + ", ".join(missing_variables)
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

print(f"\nTotal predictors: {len(predictors)}")

print(
    f"Categorical predictors: "
    f"{len(categorical_predictors)}"
)

print(
    f"Numeric predictors: "
    f"{len(numeric_predictors)}"
)


# ======================================================================
# 10. CREATE MODEL DATASET
# ======================================================================

model_data = brfss[
    ["depression"] + predictors
].copy()


# ======================================================================
# 11. CLEAN CATEGORICAL MISSING VALUES
#
# Explicitly convert pd.NA to ordinary np.nan.
# This prevents the previous SimpleImputer error:
# "boolean value of NA is ambiguous"
# ======================================================================

for variable in categorical_predictors:

    cleaned_values = np.array(
        [
            clean_categorical_value(value)
            for value in model_data[variable]
        ],
        dtype=object
    )

    model_data[variable] = pd.Series(
        cleaned_values,
        index=model_data.index,
        dtype=object
    )


# ======================================================================
# 12. CLEAN NUMERIC VARIABLES
# ======================================================================

for variable in numeric_predictors:

    model_data[variable] = pd.to_numeric(
        model_data[variable],
        errors="coerce"
    ).astype(float)

    model_data[variable] = (
        model_data[variable]
        .replace([np.inf, -np.inf], np.nan)
    )


# ======================================================================
# 13. VERIFY MISSING-VALUE FORMAT
# ======================================================================

pd_na_columns = [
    variable
    for variable in categorical_predictors
    if any(
        value is pd.NA
        for value in model_data[variable].to_numpy(
            dtype=object
        )
    )
]

if pd_na_columns:

    raise RuntimeError(
        "pd.NA objects remain in:\n"
        + ", ".join(pd_na_columns)
    )

print("\nMissing-value compatibility check: PASSED")


# ======================================================================
# 14. CHECK COMPLETELY MISSING VARIABLES
# ======================================================================

completely_missing = [
    variable
    for variable in predictors
    if model_data[variable].isna().all()
]

if completely_missing:

    raise ValueError(
        "These predictors are entirely missing:\n"
        + ", ".join(completely_missing)
    )


# ======================================================================
# 15. MISSINGNESS SUMMARY
# ======================================================================

missing_summary = pd.DataFrame({

    "Variable": predictors,

    "Missing_N":
        model_data[predictors]
        .isna()
        .sum()
        .values,

    "Missing_Percent":
        model_data[predictors]
        .isna()
        .mean()
        .values * 100
})

missing_summary = (
    missing_summary
    .sort_values(
        "Missing_Percent",
        ascending=False
    )
    .reset_index(drop=True)
)

print("\nMissingness before imputation:")

print(
    missing_summary
    .round(2)
    .to_string(index=False)
)


# ======================================================================
# 16. DEFINE X AND y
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

if set(y.unique()) != {0, 1}:

    raise ValueError(
        "Depression outcome must contain both classes 0 and 1."
    )

if y.value_counts().min() < N_FOLDS:

    raise ValueError(
        "Insufficient observations for stratified 5-fold CV."
    )

print(f"\nFinal analytical sample: {len(X):,}")

# Preserve original row information for future comparisons
source_rows = brfss.index.to_numpy()


# ======================================================================
# 17. ONE-HOT ENCODER COMPATIBILITY
#
# The shared factory is imported from brfss_common and used below.
# ======================================================================

# ======================================================================
# 18. NUMERIC IMPUTATION PIPELINE
# ======================================================================

numeric_pipeline = Pipeline([

    (
        "imputer",
        SimpleImputer(
            missing_values=np.nan,
            strategy="median"
        )
    )
])


# ======================================================================
# 19. CATEGORICAL PREPROCESSING
# LOGISTIC REGRESSION AND RANDOM FOREST
# ======================================================================

categorical_onehot_pipeline = Pipeline([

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
])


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
# 20. CATEGORICAL PREPROCESSING
# GRADIENT BOOSTING
# ======================================================================

categorical_ordinal_pipeline = Pipeline([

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
])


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
# 21. CATEGORICAL FEATURE INDICES
# ======================================================================

categorical_indices = list(
    range(len(categorical_predictors))
)


# ======================================================================
# 22. DEFINE THE THREE MODELS
#
# Same model specifications as previous analyses.
# NO class weighting.
# ======================================================================

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            class_weight=None,
            random_state=RANDOM_SEED
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=200,
            max_features="sqrt",
            class_weight=None,
            random_state=RANDOM_SEED,
            n_jobs=RF_N_JOBS
        ),

    "Gradient Boosting":
        HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=200,
            max_leaf_nodes=15,
            categorical_features=categorical_indices,
            random_state=RANDOM_SEED
        )
}


preprocessors = {

    "Logistic Regression":
        onehot_preprocessor,

    "Random Forest":
        onehot_preprocessor,

    "Gradient Boosting":
        boost_preprocessor
}


# ======================================================================
# 23. CREATE IDENTICAL STRATIFIED 5-FOLD SPLITS
# ======================================================================

cv = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=RANDOM_SEED
)

folds = list(cv.split(X, y))

print(f"\nCreated {N_FOLDS} stratified folds.")


# ======================================================================
# 24. HIGH-SENSITIVITY PARTIAL AUC
#
# Retain the previous analysis's calculation for comparability.
# Normalized area over sensitivity 0.80 to 1.00.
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

        "Sensitivity": sensitivity,
        "Specificity": specificity
    })

    roc_table = (
        roc_table
        .groupby(
            "Sensitivity",
            as_index=False
        )["Specificity"]
        .max()
        .sort_values("Sensitivity")
    )

    sensitivity = (
        roc_table["Sensitivity"].to_numpy()
    )

    specificity = (
        roc_table["Specificity"].to_numpy()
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

    sensitivity_region = np.concatenate([

        [min_sensitivity],
        sensitivity[mask],
        [1.0]
    ])

    specificity_region = np.concatenate([

        [spec_at_min],
        specificity[mask],
        [spec_at_one]
    ])

    raw_area = np.trapezoid(
        specificity_region,
        sensitivity_region
    )

    return raw_area / (1 - min_sensitivity)


# ======================================================================
# 25. PERFORMANCE METRIC FUNCTION
# ======================================================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold=0.50
):

    predicted = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predicted,
        labels=[0, 1]
    ).ravel()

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

    return {

        "Sensitivity":
            sensitivity,

        "False_Negative_Rate":
            false_negative_rate,

        "Specificity":
            specificity,

        "Precision":
            precision_score(
                y_true,
                predicted,
                zero_division=0
            ),

        "F1":
            f1_score(
                y_true,
                predicted,
                zero_division=0
            ),

        "Accuracy":
            accuracy_score(
                y_true,
                predicted
            ),

        "Balanced_Accuracy":
            balanced_accuracy_score(
                y_true,
                predicted
            ),

        "AUC":
            roc_auc_score(
                y_true,
                probabilities
            ),

        "Partial_AUC_High_Sensitivity":
            high_sensitivity_pauc(
                y_true,
                probabilities,
                MIN_SENSITIVITY_PAUC
            ),

        "TP": int(tp),
        "FN": int(fn),
        "TN": int(tn),
        "FP": int(fp)
    }


# ======================================================================
# 26. INITIALIZE OUTPUT OBJECTS
# ======================================================================

fold_results = []

oversampling_records = []

oof_predictions = {

    model_name:
        np.full(
            len(X),
            np.nan,
            dtype=float
        )

    for model_name in models
}

fold_assignments = np.zeros(
    len(X),
    dtype=int
)


# ======================================================================
# 27. RUN 5-FOLD CROSS-VALIDATION
#
# IMPORTANT:
#
# For each fold:
#
# 1. Split original training and validation data.
# 2. Learn imputation and encoding from original training data.
# 3. Randomly duplicate minority-class training observations.
# 4. Fit models on balanced training data.
# 5. Predict original, unresampled validation data.
#
# The exact same randomly oversampled training observations
# are used for all three models within each fold.
# ======================================================================

for fold_number, (
    train_index,
    validation_index
) in enumerate(folds, start=1):

    print("\n============================================================")

    print(
        f"CROSS-VALIDATION FOLD {fold_number}/{N_FOLDS}"
    )

    print("============================================================")

    # --------------------------------------------------------------
    # Original training and validation observations
    # --------------------------------------------------------------

    X_train = X.iloc[train_index]

    y_train = y.iloc[train_index].to_numpy()

    X_validation = X.iloc[validation_index]

    y_validation = y.iloc[validation_index].to_numpy()

    fold_assignments[validation_index] = fold_number

    # Check that preprocessing will not drop an all-missing column
    fold_missing = [
        column
        for column in predictors
        if X_train[column].isna().all()
    ]

    if fold_missing:

        raise RuntimeError(
            f"Fold {fold_number} has completely missing "
            f"training predictors: {fold_missing}"
        )

    # --------------------------------------------------------------
    # Original class counts
    # --------------------------------------------------------------

    before_counts = np.bincount(
        y_train,
        minlength=2
    )

    # --------------------------------------------------------------
    # RANDOM OVERSAMPLING
    #
    # Resample training-row positions.
    # This guarantees that all models use exactly the same duplicated
    # observations and avoids resampling the validation data.
    # --------------------------------------------------------------

    ros = RandomOverSampler(

        sampling_strategy=SAMPLING_STRATEGY,

        random_state=RANDOM_SEED,

        replacement=True

    ) if False else RandomOverSampler(

        sampling_strategy=SAMPLING_STRATEGY,

        random_state=RANDOM_SEED

    )

    training_positions = np.arange(
        len(y_train)
    ).reshape(-1, 1)

    resampled_positions, y_train_resampled = (
        ros.fit_resample(
            training_positions,
            y_train
        )
    )

    resampled_positions = (
        resampled_positions
        .ravel()
        .astype(int)
    )

    # --------------------------------------------------------------
    # Class counts after oversampling
    # --------------------------------------------------------------

    after_counts = np.bincount(
        y_train_resampled,
        minlength=2
    )

    if after_counts[0] != after_counts[1]:

        raise RuntimeError(
            f"Fold {fold_number}: "
            "training classes are not balanced."
        )

    print("\nBefore random oversampling:")

    print(
        f"No depression: {before_counts[0]:,}"
    )

    print(
        f"Depression:    {before_counts[1]:,}"
    )

    print("\nAfter random oversampling:")

    print(
        f"No depression: {after_counts[0]:,}"
    )

    print(
        f"Depression:    {after_counts[1]:,}"
    )

    print(
        f"Duplicated depression observations: "
        f"{after_counts[1] - before_counts[1]:,}"
    )

    # --------------------------------------------------------------
    # Document oversampling and validation sample sizes
    # --------------------------------------------------------------

    validation_counts = np.bincount(
        y_validation,
        minlength=2
    )

    oversampling_records.append({

        "Fold":
            fold_number,

        "Training_N_Before":
            len(y_train),

        "No_Depression_Before":
            int(before_counts[0]),

        "Depression_Before":
            int(before_counts[1]),

        "Duplicated_Depression_Added":
            int(after_counts[1] - before_counts[1]),

        "No_Depression_After":
            int(after_counts[0]),

        "Depression_After":
            int(after_counts[1]),

        "Training_N_After":
            len(y_train_resampled),

        "Validation_N":
            len(y_validation),

        "Validation_No_Depression":
            int(validation_counts[0]),

        "Validation_Depression":
            int(validation_counts[1])
    })

    # --------------------------------------------------------------
    # Fit the three models
    # --------------------------------------------------------------

    for model_name, base_model in models.items():

        print(
            f"\nFitting {model_name} "
            f"- Fold {fold_number}/{N_FOLDS}",
            flush=True
        )

        # Fresh preprocessing object for this fold
        preprocessor = clone(
            preprocessors[model_name]
        )

        # ----------------------------------------------------------
        # Learn imputation / encoding from ORIGINAL TRAINING FOLD.
        #
        # The validation data and duplicated observations do not
        # determine the imputation values.
        # ----------------------------------------------------------

        X_train_processed = (
            preprocessor.fit_transform(X_train)
        )

        # Apply training-derived preprocessing to validation data
        X_validation_processed = (
            preprocessor.transform(X_validation)
        )

        # ----------------------------------------------------------
        # Duplicate selected training observations after preprocessing.
        #
        # Works with both sparse one-hot matrices and dense
        # ordinal-encoded matrices.
        # ----------------------------------------------------------

        X_train_resampled = (
            X_train_processed[resampled_positions]
        )

        if (
            X_train_resampled.shape[0]
            != len(y_train_resampled)
        ):

            raise RuntimeError(
                "Resampled X and y have inconsistent lengths."
            )

        # Fresh model
        model = clone(base_model)

        # Fit WITHOUT class weighting
        model.fit(
            X_train_resampled,
            y_train_resampled
        )

        # ----------------------------------------------------------
        # Predict untouched validation observations
        # ----------------------------------------------------------

        probability = model.predict_proba(
            X_validation_processed
        )[:, 1]

        if not np.isfinite(probability).all():

            raise RuntimeError(
                f"{model_name}, fold {fold_number}: "
                "invalid predicted probabilities."
            )

        oof_predictions[model_name][
            validation_index
        ] = probability

        # Calculate metrics at 0.50 cutoff
        metrics = calculate_metrics(
            y_validation,
            probability,
            threshold=CLASSIFICATION_THRESHOLD
        )

        metrics["Model"] = model_name

        metrics["Fold"] = fold_number

        metrics["Validation_N"] = len(
            validation_index
        )

        fold_results.append(metrics)

        print(
            f"AUC: {metrics['AUC']:.4f} | "
            f"Sensitivity: {metrics['Sensitivity']:.4f} | "
            f"FNR: {metrics['False_Negative_Rate']:.4f} | "
            f"Specificity: {metrics['Specificity']:.4f}",
            flush=True
        )

        # ----------------------------------------------------------
        # Release model and processed matrices to reduce RAM usage
        # ----------------------------------------------------------

        del model
        del preprocessor
        del X_train_processed
        del X_train_resampled
        del X_validation_processed

        gc.collect()


# ======================================================================
# 28. VERIFY COMPLETE OUT-OF-FOLD PREDICTIONS
# ======================================================================

if np.any(fold_assignments == 0):

    raise RuntimeError(
        "Some observations were not assigned to a validation fold."
    )

for model_name, probability in oof_predictions.items():

    if not np.isfinite(probability).all():

        raise RuntimeError(
            f"{model_name} has incomplete OOF predictions."
        )

if len(fold_results) != len(models) * N_FOLDS:

    raise RuntimeError(
        "Not all 15 model-fold combinations completed."
    )

print("\nAll 15 model-fold combinations completed successfully.")


# ======================================================================
# 29. RANDOM OVERSAMPLING SUMMARY
# ======================================================================

oversampling_summary = pd.DataFrame(
    oversampling_records
)

print("\n============================================================")
print("RANDOM OVERSAMPLING CLASS DISTRIBUTION")
print("============================================================")

print(
    oversampling_summary.to_string(index=False)
)


# ======================================================================
# 30. FOLD-LEVEL RESULTS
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

fold_results = pd.DataFrame(
    fold_results
)

column_order = [

    "Model",
    "Fold",
    "Validation_N"

] + metric_names + [

    "TP",
    "FN",
    "TN",
    "FP"
]

fold_results = fold_results[column_order]

print("\n============================================================")
print("RANDOM OVERSAMPLING: 5-FOLD RESULTS")
print("============================================================")

print(
    fold_results
    .round(4)
    .to_string(index=False)
)


# ======================================================================
# 31. MEAN AND SD ACROSS 5 FOLDS
# ======================================================================

summary_rows = []

for model_name in models:

    current = fold_results.loc[
        fold_results["Model"] == model_name
    ]

    row = {
        "Model": model_name
    }

    for metric in metric_names:

        row[f"{metric}_Mean"] = (
            current[metric].mean()
        )

        row[f"{metric}_SD"] = (
            current[metric].std(ddof=1)
        )

    summary_rows.append(row)


cv_summary = pd.DataFrame(
    summary_rows
)

print("\n============================================================")
print("5-FOLD PERFORMANCE: MEAN +/- SD")
print("============================================================")

for _, row in cv_summary.iterrows():

    print(f"\n{row['Model']}")

    for metric in metric_names:

        print(
            f"{metric}: "
            f"{row[f'{metric}_Mean']:.4f} "
            f"+/- "
            f"{row[f'{metric}_SD']:.4f}"
        )


# ======================================================================
# 32. POOLED OUT-OF-FOLD PERFORMANCE
# ======================================================================

pooled_rows = []

for model_name in models:

    probability = oof_predictions[
        model_name
    ]

    metrics = calculate_metrics(
        y,
        probability,
        threshold=CLASSIFICATION_THRESHOLD
    )

    metrics["Model"] = model_name

    pooled_rows.append(metrics)


pooled_results = pd.DataFrame(
    pooled_rows
)

pooled_results = pooled_results[

    ["Model"]

    + metric_names

    + ["TP", "FN", "TN", "FP"]
]

print("\n============================================================")
print("POOLED RANDOM OVERSAMPLING PERFORMANCE")
print("============================================================")

print(
    pooled_results
    .round(4)
    .to_string(index=False)
)


# ======================================================================
# 33. SAVE OUT-OF-FOLD PREDICTIONS
# ======================================================================

oof_data = pd.DataFrame({

    "Source_Row_Index":
        source_rows,

    "Fold":
        fold_assignments,

    "Actual_Depression":
        y.to_numpy()
})

for model_name in models:

    safe_name = model_name.replace(
        " ",
        "_"
    )

    probability = oof_predictions[
        model_name
    ]

    oof_data[
        f"{safe_name}_Probability"
    ] = probability

    oof_data[
        f"{safe_name}_Prediction"
    ] = (
        probability >= CLASSIFICATION_THRESHOLD
    ).astype(int)


# ======================================================================
# 34. CREATE ROC CURVES
# ======================================================================

fig, ax = plt.subplots(
    figsize=(9, 7)
)

for model_name in models:

    probability = oof_predictions[
        model_name
    ]

    fpr, tpr, _ = roc_curve(
        y,
        probability
    )

    auc_value = roc_auc_score(
        y,
        probability
    )

    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{model_name} (AUC = {auc_value:.3f})"
    )


ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1,
    label="Random classification"
)

ax.set_xlabel("False Positive Rate")

ax.set_ylabel("Sensitivity")

ax.set_title(
    "5-Fold Cross-Validated ROC Curves\n"
    "Random Oversampling Sensitivity Analysis"
)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)

ax.legend(loc="lower right")

fig.tight_layout()

fig.savefig(
    roc_plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ======================================================================
# 35. READ PREVIOUS MODEL RESULTS
#
# Compare methods using the same imputed analytical population.
# Complete-case baseline is not included in this direct comparison
# because it uses a different sample.
# ======================================================================

def read_previous_results(path, method_name):

    if not path.exists():

        print(f"\n{method_name} file not found:")
        print(path)

        return None

    try:

        previous = pd.read_excel(
            path,
            sheet_name="Pooled_OOF"
        )

        required_columns = (
            ["Model"] + metric_names
        )

        missing_columns = [

            column
            for column in required_columns
            if column not in previous.columns
        ]

        if missing_columns:

            print(
                f"\n{method_name} file has missing columns:"
            )

            print(missing_columns)

            return None

        # Verify expected models
        if (
            len(previous) != len(models)
            or set(previous["Model"]) != set(models)
        ):

            print(
                f"\n{method_name}: unexpected model names."
            )

            return None

        # Verify evaluation sample size and class counts
        count_columns = ["TP", "FN", "TN", "FP"]

        if all(
            column in previous.columns
            for column in count_columns
        ):

            previous_n = previous[
                count_columns
            ].sum(axis=1)

            previous_positive = (
                previous["TP"] + previous["FN"]
            )

            previous_negative = (
                previous["TN"] + previous["FP"]
            )

            if (
                not (previous_n == len(y)).all()
                or not (
                    previous_positive == int(y.sum())
                ).all()
                or not (
                    previous_negative
                    == int((y == 0).sum())
                ).all()
            ):

                print(
                    f"\nWARNING: {method_name} used a "
                    "different evaluation population."
                )

                print(
                    "Skipping this method in the direct comparison."
                )

                return None

        previous = previous[
            required_columns
        ].copy()

        for metric in metric_names:

            previous[metric] = pd.to_numeric(
                previous[metric],
                errors="raise"
            )

        if not np.isfinite(
            previous[metric_names].to_numpy()
        ).all():

            print(
                f"\n{method_name}: invalid performance metrics."
            )

            return None

        previous.insert(
            1,
            "Method",
            method_name
        )

        return previous

    except Exception as error:

        print(
            f"\nCould not read {method_name} results:"
        )

        print(error)

        return None


# ======================================================================
# 36. CREATE COMPARISON OF ALL IMBALANCE METHODS
# ======================================================================

previous_files = [

    (
        unweighted_results_path,
        "Unweighted"
    ),

    (
        weighted_results_path,
        "Class Weighting"
    ),

    (
        smotenc_results_path,
        "SMOTENC"
    )
]

comparison_tables = []

for path, method_name in previous_files:

    previous_results = read_previous_results(
        path,
        method_name
    )

    if previous_results is not None:

        comparison_tables.append(
            previous_results
        )


# Add current random oversampling results
ros_comparison = pooled_results[
    ["Model"] + metric_names
].copy()

ros_comparison.insert(
    1,
    "Method",
    "Random Oversampling"
)

comparison_tables.append(
    ros_comparison
)

all_methods_comparison = pd.concat(
    comparison_tables,
    ignore_index=True
)


# ======================================================================
# 37. PRINT COMPARISON OF ALL METHODS
# ======================================================================

print("\n============================================================")
print("COMPARISON OF ALL IMBALANCE METHODS")
print("============================================================")

display_columns = [

    "Model",
    "Method",
    "AUC",
    "Sensitivity",
    "False_Negative_Rate",
    "Specificity",
    "Precision",
    "F1",
    "Balanced_Accuracy",
    "Partial_AUC_High_Sensitivity"
]

print(
    all_methods_comparison[display_columns]
    .round(4)
    .to_string(index=False)
)


# ======================================================================
# 38. CREATE WIDE COMPARISON TABLE
# ======================================================================

wide_comparison = (
    all_methods_comparison
    .pivot(
        index="Model",
        columns="Method",
        values=metric_names
    )
)

wide_comparison.columns = [

    f"{metric}_{method.replace(' ', '_')}"

    for metric, method in wide_comparison.columns
]

wide_comparison = (
    wide_comparison.reset_index()
)


# ======================================================================
# 39. CALCULATE CHANGES VS UNWEIGHTED IMPUTED MODELS
# ======================================================================

delta_results = None

unweighted = all_methods_comparison.loc[
    all_methods_comparison["Method"] == "Unweighted"
].copy()

if not unweighted.empty:

    unweighted = unweighted[
        ["Model"] + metric_names
    ]

    delta_results = (
        all_methods_comparison
        .merge(
            unweighted,
            on="Model",
            suffixes=("", "_Unweighted")
        )
    )

    for metric in metric_names:

        delta_results[f"{metric}_Delta"] = (

            delta_results[metric]

            -

            delta_results[
                f"{metric}_Unweighted"
            ]
        )

    delta_columns = [

        "Model",
        "Method"

    ] + [

        f"{metric}_Delta"

        for metric in metric_names
    ]

    delta_results = delta_results[
        delta_columns
    ]


# ======================================================================
# 40. CREATE AUC COMPARISON BAR PLOT
# ======================================================================

auc_table = all_methods_comparison.pivot(

    index="Model",

    columns="Method",

    values="AUC"
)

model_order = [

    "Logistic Regression",
    "Random Forest",
    "Gradient Boosting"
]

method_order = [

    "Unweighted",
    "Class Weighting",
    "SMOTENC",
    "Random Oversampling"
]

auc_table = auc_table.reindex(
    model_order
)

available_methods = [

    method
    for method in method_order
    if method in auc_table.columns
]

auc_table = auc_table[
    available_methods
]

ax = auc_table.plot(

    kind="bar",

    figsize=(12, 7),

    width=0.80,

    edgecolor="black"
)

ax.set_title(
    "Comparison of AUC Across Class-Imbalance Methods"
)

ax.set_xlabel("Prediction Model")

ax.set_ylabel("Pooled Cross-Validated AUC")

ax.set_ylim(0, 1.0)

ax.tick_params(
    axis="x",
    labelrotation=0
)

ax.legend(
    title="Imbalance Method",
    loc="lower right"
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.3f",
        padding=3,
        fontsize=9
    )

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.3
)

fig = ax.get_figure()

fig.tight_layout()

fig.savefig(
    auc_plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ======================================================================
# 41. CREATE ANALYSIS SETTINGS TABLE
# ======================================================================

analysis_settings = pd.DataFrame({

    "Setting": [

        "Analytical sample size",
        "Number of predictors",
        "Cross-validation folds",
        "Random seed",
        "Classification threshold",
        "Numeric missing-data handling",
        "Categorical missing-data handling",
        "Class imbalance method",
        "Sampling strategy",
        "Class weighting",
        "SMOTENC",
        "Validation resampling",
        "Scikit-learn version"
    ],

    "Value": [

        len(y),
        len(predictors),
        N_FOLDS,
        RANDOM_SEED,
        CLASSIFICATION_THRESHOLD,
        "Training-fold median",
        "Training-fold most frequent category",
        "Random oversampling",
        SAMPLING_STRATEGY,
        "None",
        "Not used",
        "None",
        sklearn.__version__
    ]
})


# ======================================================================
# 42. SAVE ALL RESULTS TO EXCEL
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

    oversampling_summary.to_excel(
        writer,
        sheet_name="ROS_Class_Balance",
        index=False
    )

    missing_summary.to_excel(
        writer,
        sheet_name="Missingness",
        index=False
    )

    oof_data.to_excel(
        writer,
        sheet_name="OOF_Predictions",
        index=False
    )

    all_methods_comparison.to_excel(
        writer,
        sheet_name="All_Methods_Comparison",
        index=False
    )

    wide_comparison.to_excel(
        writer,
        sheet_name="Wide_Comparison",
        index=False
    )

    auc_table.to_excel(
        writer,
        sheet_name="AUC_Comparison"
    )

    analysis_settings.to_excel(
        writer,
        sheet_name="Analysis_Settings",
        index=False
    )

    if delta_results is not None:

        delta_results.to_excel(
            writer,
            sheet_name="Change_vs_Unweighted",
            index=False
        )


# ======================================================================
# 43. FINAL SUMMARY
# ======================================================================

print("\n============================================================")
print("RANDOM OVERSAMPLING SENSITIVITY ANALYSIS COMPLETE")
print("============================================================")

print(f"\nAnalytical sample: {len(y):,}")

print("\nClass imbalance method:")
print("Random Oversampling")

print("\nTraining class ratio:")
print("1:1")

print("\nCross-validation:")
print("Stratified 5-fold CV")

print("\nClassification threshold:")
print(CLASSIFICATION_THRESHOLD)

print("\nClass weighting:")
print("None")

print("\nSMOTENC:")
print("Not used")

print("\nValidation resampling:")
print("None")

print("\nExcel results saved to:")
print(output_path)

print("\nROC plot saved to:")
print(roc_plot_path)

print("\nAUC comparison plot saved to:")
print(auc_plot_path)

print("\n============================================================")
print("FINAL RANDOM OVERSAMPLING RESULTS")
print("============================================================")

print(
    pooled_results
    .round(4)
    .to_string(index=False)
)