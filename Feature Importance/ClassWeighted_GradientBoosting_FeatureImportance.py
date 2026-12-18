# ======================================================================
# BRFSS 2025 CAPSTONE
# FINAL MODEL: CLASS-WEIGHTED GRADIENT BOOSTING
#
# FEATURE IMPORTANCE AND SHAP ANALYSIS
#
# 1. Five-fold cross-validated permutation importance
# 2. SHAP global feature importance
# 3. SHAP beeswarm summary plot
# 4. Combined feature importance rankings
# 5. SHAP category-level interpretation
#
# MODEL:
#   HistGradientBoostingClassifier
#   class_weight = "balanced"
#
# MISSING DATA:
#   Numeric: Median imputation
#   Categorical: Most-frequent-category imputation
#
# CROSS-VALIDATION:
#   Stratified 5-fold CV
#
# NO SMOTE
# NO random oversampling
# NO undersampling
#
# SHAP:
#   Model-agnostic Permutation SHAP
#   Model output = raw decision score (log-odds scale)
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
)

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    roc_auc_score,
    confusion_matrix,
    f1_score,
    balanced_accuracy_score
)

try:
    import shap

except ImportError:
    raise ImportError(
        "SHAP is not installed.\n"
        "Run: python -m pip install shap"
    )


# ======================================================================
# 2. ANALYSIS SETTINGS
# ======================================================================

RANDOM_SEED = 2026

N_FOLDS = 5

CLASSIFICATION_THRESHOLD = 0.50

N_PERMUTATION_REPEATS = 5

TOP_N_FEATURES = 20

# --------------------------------------------------------------
# Permutation importance validation sample size
#
# None = use the entire validation fold.
#
# If runtime is too high, change to 15000.
# --------------------------------------------------------------

PERMUTATION_SAMPLE_SIZE = None

# --------------------------------------------------------------
# SHAP settings
#
# Explain a random sample from the full analytical population.
# Increase SHAP_SAMPLE_SIZE if additional precision is needed.
# --------------------------------------------------------------

SHAP_SAMPLE_SIZE = 500

SHAP_BACKGROUND_SIZE = 32

SHAP_PERMUTATION_CYCLES = 3

SHAP_BATCH_SIZE = 256

np.random.seed(RANDOM_SEED)

print("Scikit-learn version:", sklearn.__version__)
print("SHAP version:", shap.__version__)


# ======================================================================
# 3. FILE PATHS
# ======================================================================

output_directory = (
    file_path.parent
    / "ClassWeighted_GradientBoosting_Interpretation"
)

output_directory.mkdir(
    parents=True,
    exist_ok=True
)

permutation_plot_path = (
    output_directory
    / "ClassWeighted_GB_Permutation_Importance.png"
)

shap_bar_path = (
    output_directory
    / "ClassWeighted_GB_SHAP_Bar.png"
)

shap_beeswarm_path = (
    output_directory
    / "ClassWeighted_GB_SHAP_Beeswarm.png"
)

comparison_plot_path = (
    output_directory
    / "ClassWeighted_GB_Importance_Comparison.png"
)

excel_path = (
    output_directory
    / "ClassWeighted_GB_Feature_Importance.xlsx"
)

if not file_path.exists():
    raise FileNotFoundError(
        f"Input file not found:\n{file_path}"
    )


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

original_n = len(brfss)

# Retain all respondents with valid depression outcome

brfss = brfss.loc[
    brfss["depression"].notna()
].copy()

brfss["depression"] = (
    brfss["depression"]
    .astype(np.int8)
)

print(f"\nValid outcome N: {len(brfss):,}")

print(
    f"Missing outcome excluded: "
    f"{original_n - len(brfss):,}"
)

print("\nOutcome counts:")

print(
    brfss["depression"]
    .value_counts()
    .sort_index()
)

print("\nOutcome percentages:")

print(
    (
        brfss["depression"]
        .value_counts(normalize=True)
        .sort_index()
        * 100
    ).round(2)
)


# ======================================================================
# 6. DEFINE PREDICTORS
#
# EXACT SAME 40 PREDICTORS AS PREVIOUS ANALYSES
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


missing_variables = [
    variable
    for variable in predictors
    if variable not in brfss.columns
]

if missing_variables:

    raise ValueError(
        "Missing predictor variables:\n"
        + ", ".join(missing_variables)
    )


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

# ColumnTransformer places categorical predictors first,
# followed by numeric predictors.

transformed_feature_names = (
    categorical_predictors
    + numeric_predictors
)

categorical_indices = list(
    range(len(categorical_predictors))
)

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
# 8. CREATE MODEL DATASET
#
# Keep missing predictor values for imputation.
# ======================================================================

model_data = brfss[
    ["depression"] + predictors
].copy()


# ======================================================================
# 9. ROBUST CATEGORICAL MISSING-VALUE CLEANING
#
# Convert pd.NA to ordinary np.nan to avoid the previous
# sklearn SimpleImputer error.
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
# 10. CLEAN NUMERIC PREDICTORS
# ======================================================================

for variable in numeric_predictors:

    model_data[variable] = (
        pd.to_numeric(
            model_data[variable],
            errors="coerce"
        )
        .astype(float)
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
    )


# ======================================================================
# 11. VERIFY MISSING-VALUE FORMAT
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
        "pd.NA values remain in:\n"
        + ", ".join(pd_na_columns)
    )


all_missing_columns = [

    variable

    for variable in predictors

    if model_data[variable].isna().all()
]

if all_missing_columns:

    raise ValueError(
        "Completely missing predictors:\n"
        + ", ".join(all_missing_columns)
    )

print("\nMissing-value compatibility check: PASSED")


# ======================================================================
# 12. CREATE MISSINGNESS SUMMARY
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


# ======================================================================
# 13. DEFINE X AND y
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

source_rows = brfss.index.to_numpy()

if set(y.unique()) != {0, 1}:
    raise ValueError(
        "The outcome must contain both classes 0 and 1."
    )

if y.value_counts().min() < N_FOLDS:
    raise ValueError(
        "Insufficient observations for stratified CV."
    )

print(f"\nFinal analytical sample: {len(X):,}")


# ======================================================================
# 14. CREATE CATEGORICAL PREPROCESSING PIPELINE
# ======================================================================

categorical_pipeline = Pipeline([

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


# ======================================================================
# 15. CREATE NUMERIC PREPROCESSING PIPELINE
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
# 16. COMBINE PREPROCESSORS
# ======================================================================

preprocessor = ColumnTransformer(

    transformers=[

        (
            "categorical",
            categorical_pipeline,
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
# 17. DEFINE FINAL CLASS-WEIGHTED GRADIENT BOOSTING MODEL
#
# Same hyperparameters as Sensitivity Analysis 3A.
# ======================================================================

gradient_boosting = HistGradientBoostingClassifier(

    learning_rate=0.05,

    max_iter=200,

    max_leaf_nodes=15,

    categorical_features=categorical_indices,

    class_weight="balanced",

    random_state=RANDOM_SEED
)


final_pipeline = Pipeline([

    (
        "preprocess",
        preprocessor
    ),

    (
        "model",
        gradient_boosting
    )
])


# ======================================================================
# 18. CREATE SAME STRATIFIED 5-FOLD CV SPLITS
# ======================================================================

cv = StratifiedKFold(

    n_splits=N_FOLDS,

    shuffle=True,

    random_state=RANDOM_SEED
)

folds = list(
    cv.split(X, y)
)


# ======================================================================
# 19. PERFORMANCE METRIC FUNCTION
# ======================================================================

def calculate_metrics(
    y_true,
    probability,
    threshold=0.50
):

    prediction = (
        probability >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        prediction,
        labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn)

    specificity = tn / (tn + fp)

    return {

        "AUC":
            roc_auc_score(
                y_true,
                probability
            ),

        "Sensitivity":
            sensitivity,

        "False_Negative_Rate":
            1 - sensitivity,

        "Specificity":
            specificity,

        "Precision":
            tp / (tp + fp)
            if (tp + fp) > 0
            else 0,

        "Accuracy":
            (tp + tn) / (tp + tn + fp + fn),

        "F1":
            f1_score(
                y_true,
                prediction,
                zero_division=0
            ),

        "Balanced_Accuracy":
            balanced_accuracy_score(
                y_true,
                prediction
            ),

        "TP": int(tp),

        "FN": int(fn),

        "TN": int(tn),

        "FP": int(fp)
    }


# ======================================================================
# 20. INITIALIZE CROSS-VALIDATION RESULTS
# ======================================================================

fold_results = []

permutation_records = []

oof_probability = np.full(
    len(X),
    np.nan,
    dtype=float
)

fold_assignments = np.zeros(
    len(X),
    dtype=int
)


# ======================================================================
# 21. RUN CROSS-VALIDATED PERMUTATION IMPORTANCE
#
# For each fold:
#
#   1. Fit imputation and encoding using training data only.
#   2. Fit class-weighted gradient boosting.
#   3. Evaluate untouched validation data.
#   4. Shuffle one validation predictor at a time.
#   5. Measure the reduction in AUC.
#
# Repeat each permutation five times.
#
# Importance is evaluated on validation data, NOT training data.
# ======================================================================

print("\n============================================================")
print("CROSS-VALIDATED PERMUTATION IMPORTANCE")
print("============================================================")


for fold_number, (
    train_index,
    validation_index
) in enumerate(folds, start=1):

    print(
        f"\nFold {fold_number}/{N_FOLDS}",
        flush=True
    )

    X_train = X.iloc[train_index]

    y_train = y.iloc[train_index]

    X_validation = X.iloc[validation_index]

    y_validation = y.iloc[validation_index]

    fold_assignments[validation_index] = fold_number

    # Verify no entirely missing training-fold predictors

    fold_missing = [

        variable

        for variable in predictors

        if X_train[variable].isna().all()
    ]

    if fold_missing:

        raise RuntimeError(
            f"Fold {fold_number}: "
            f"Completely missing features: {fold_missing}"
        )

    # ----------------------------------------------------------
    # Fit fresh pipeline
    # ----------------------------------------------------------

    fitted_pipeline = clone(
        final_pipeline
    )

    fitted_pipeline.fit(
        X_train,
        y_train
    )

    # ----------------------------------------------------------
    # Predict original validation data
    # ----------------------------------------------------------

    probability = fitted_pipeline.predict_proba(
        X_validation
    )[:, 1]

    if not np.isfinite(probability).all():

        raise RuntimeError(
            f"Invalid predictions in Fold {fold_number}"
        )

    oof_probability[
        validation_index
    ] = probability

    # ----------------------------------------------------------
    # Calculate validation performance
    # ----------------------------------------------------------

    metrics = calculate_metrics(
        y_validation,
        probability,
        CLASSIFICATION_THRESHOLD
    )

    metrics["Fold"] = fold_number

    metrics["Validation_N"] = len(
        validation_index
    )

    fold_results.append(metrics)

    print(
        f"AUC = {metrics['AUC']:.4f} | "
        f"Sensitivity = {metrics['Sensitivity']:.4f} | "
        f"FNR = {metrics['False_Negative_Rate']:.4f}",
        flush=True
    )

    # ----------------------------------------------------------
    # Transform validation features using fitted preprocessing
    #
    # There is one transformed column per original predictor.
    # ----------------------------------------------------------

    fitted_preprocessor = (
        fitted_pipeline.named_steps["preprocess"]
    )

    fitted_model = (
        fitted_pipeline.named_steps["model"]
    )

    X_validation_processed = np.asarray(

        fitted_preprocessor.transform(
            X_validation
        ),

        dtype=float
    )

    if (
        X_validation_processed.shape[1]
        != len(transformed_feature_names)
    ):

        raise RuntimeError(
            "Transformed predictor count is incorrect."
        )

    # ----------------------------------------------------------
    # Optional validation subsampling for faster importance
    # ----------------------------------------------------------

    if (
        PERMUTATION_SAMPLE_SIZE is not None

        and

        len(X_validation_processed)
        > PERMUTATION_SAMPLE_SIZE
    ):

        rng = np.random.default_rng(
            RANDOM_SEED + fold_number
        )

        sample_positions = rng.choice(

            len(X_validation_processed),

            size=PERMUTATION_SAMPLE_SIZE,

            replace=False
        )

        X_permutation = (
            X_validation_processed[sample_positions]
        )

        y_permutation = (
            y_validation.to_numpy()[sample_positions]
        )

    else:

        X_permutation = X_validation_processed

        y_permutation = y_validation.to_numpy()

    if len(np.unique(y_permutation)) != 2:

        raise RuntimeError(
            "Permutation sample must contain both classes."
        )

    # ----------------------------------------------------------
    # Permutation importance
    #
    # Scoring = AUC
    # Importance = original AUC - permuted AUC
    # ----------------------------------------------------------

    print(
        "Calculating permutation importance...",
        flush=True
    )

    importance = permutation_importance(

        fitted_model,

        X_permutation,

        y_permutation,

        scoring="roc_auc",

        n_repeats=N_PERMUTATION_REPEATS,

        random_state=RANDOM_SEED + fold_number,

        n_jobs=1
    )

    # ----------------------------------------------------------
    # Save importance for every predictor and repeat
    # ----------------------------------------------------------

    for j, variable in enumerate(
        transformed_feature_names
    ):

        for repeat_number in range(
            N_PERMUTATION_REPEATS
        ):

            permutation_records.append({

                "Fold":
                    fold_number,

                "Variable":
                    variable,

                "Repeat":
                    repeat_number + 1,

                "AUC_Decrease":
                    importance.importances[
                        j,
                        repeat_number
                    ],

                "Validation_N":
                    len(y_permutation)
            })

    print(
        f"Fold {fold_number} completed.",
        flush=True
    )

    # Release memory before next fold

    del fitted_pipeline
    del fitted_model
    del fitted_preprocessor
    del X_validation_processed
    del X_permutation
    del importance

    gc.collect()


# ======================================================================
# 22. VERIFY COMPLETE CV RESULTS
# ======================================================================

if not np.isfinite(oof_probability).all():

    raise RuntimeError(
        "Incomplete out-of-fold predictions."
    )

if np.any(fold_assignments == 0):

    raise RuntimeError(
        "Incomplete cross-validation assignments."
    )

if len(fold_results) != N_FOLDS:

    raise RuntimeError(
        "Not all cross-validation folds completed."
    )


# ======================================================================
# 23. CROSS-VALIDATION PERFORMANCE SUMMARY
# ======================================================================

fold_results = pd.DataFrame(
    fold_results
)

pooled_metrics = calculate_metrics(

    y,

    oof_probability,

    CLASSIFICATION_THRESHOLD
)

pooled_results = pd.DataFrame([
    pooled_metrics
])

cv_summary = pd.DataFrame({

    "Metric": [

        "AUC",
        "Sensitivity",
        "False_Negative_Rate",
        "Specificity",
        "Precision",
        "Accuracy",
        "F1",
        "Balanced_Accuracy"
    ]
})

cv_summary["Mean"] = [

    fold_results[metric].mean()

    for metric in cv_summary["Metric"]
]

cv_summary["SD"] = [

    fold_results[metric].std(ddof=1)

    for metric in cv_summary["Metric"]
]

print("\n============================================================")
print("FINAL MODEL CROSS-VALIDATED PERFORMANCE")
print("============================================================")

print(
    pooled_results
    .round(4)
    .to_string(index=False)
)

print("\nMean +/- SD across folds:")

print(
    cv_summary
    .round(4)
    .to_string(index=False)
)


# ======================================================================
# 24. SUMMARIZE PERMUTATION IMPORTANCE
#
# First calculate mean importance within each fold.
# Then calculate mean and SD across five folds.
#
# Error bars therefore represent fold-to-fold SD.
# ======================================================================

permutation_raw = pd.DataFrame(
    permutation_records
)

permutation_by_fold = (

    permutation_raw

    .groupby(
        ["Variable", "Fold"],
        as_index=False
    )

    .agg(

        Fold_Mean_AUC_Decrease=(
            "AUC_Decrease",
            "mean"
        ),

        Within_Fold_SD=(
            "AUC_Decrease",
            "std"
        )
    )
)

permutation_summary = (

    permutation_by_fold

    .groupby(
        "Variable",
        as_index=False
    )

    .agg(

        Mean_AUC_Decrease=(
            "Fold_Mean_AUC_Decrease",
            "mean"
        ),

        SD_AUC_Decrease=(
            "Fold_Mean_AUC_Decrease",
            "std"
        )
    )

    .sort_values(
        "Mean_AUC_Decrease",
        ascending=False
    )

    .reset_index(drop=True)
)

permutation_summary.insert(

    0,

    "Permutation_Rank",

    np.arange(
        1,
        len(permutation_summary) + 1
    )
)

print("\n============================================================")
print("PERMUTATION FEATURE IMPORTANCE")
print("============================================================")

print(
    permutation_summary
    .head(TOP_N_FEATURES)
    .round(5)
    .to_string(index=False)
)

# Save intermediate results so they are retained even
# if SHAP subsequently encounters a problem.

permutation_summary.to_csv(

    output_directory
    / "Permutation_Importance_Intermediate.csv",

    index=False
)


# ======================================================================
# 25. FEATURE LABELS FOR PUBLICATION-QUALITY FIGURES
# ======================================================================

feature_labels = {

    "state_name": "State",
    "urban_rural": "Urban/rural residence",
    "race_eth": "Race/ethnicity",
    "age_group": "Age group",
    "sex": "Sex",
    "marital_status": "Marital status",
    "veteran": "Veteran status",

    "education": "Education",
    "income": "Income",
    "employment": "Employment",
    "housing": "Housing status",
    "children_cat": "Number of children",

    "insured": "Health insurance",
    "insurance_source": "Insurance source",
    "personal_provider": "Personal healthcare provider",
    "cost_barrier": "Healthcare cost barrier",
    "routine_checkup": "Routine checkup",

    "smoking_status": "Smoking status",
    "current_ecig": "E-cigarette use",
    "binge_drinking": "Binge drinking",
    "heavy_drinking": "Heavy drinking",
    "physically_active": "Physical activity",
    "sleep_hours": "Sleep duration",
    "bmi_category": "BMI category",

    "general_health": "General health",
    "physical_health_days": "Physically unhealthy days",

    "diabetes_status": "Diabetes status",
    "copd": "COPD",
    "stroke": "Stroke",
    "arthritis": "Arthritis",
    "heart_attack": "Heart attack",
    "coronary_hd": "Coronary heart disease",
    "asthma": "Asthma",
    "kidney_disease": "Kidney disease",

    "hearing_difficulty": "Hearing difficulty",
    "vision_difficulty": "Vision difficulty",
    "cognitive_difficulty": "Cognitive difficulty",
    "walking_difficulty": "Walking difficulty",
    "selfcare_difficulty": "Self-care difficulty",
    "independent_difficulty": "Independent living difficulty"
}

display_feature_names = [

    feature_labels.get(
        variable,
        variable
    )

    for variable in transformed_feature_names
]


# ======================================================================
# 26. CREATE PERMUTATION IMPORTANCE PLOT
# ======================================================================

plot_data = (

    permutation_summary

    .head(TOP_N_FEATURES)

    .sort_values(
        "Mean_AUC_Decrease",
        ascending=True
    )
)

plot_labels = (

    plot_data["Variable"]

    .map(feature_labels)

    .fillna(plot_data["Variable"])
)

fig, ax = plt.subplots(
    figsize=(11, 9)
)

ax.barh(

    plot_labels,

    plot_data["Mean_AUC_Decrease"],

    xerr=plot_data["SD_AUC_Decrease"],

    color="#2878B5",

    alpha=0.9,

    capsize=3
)

ax.axvline(
    0,
    color="black",
    linewidth=0.8
)

ax.set_xlabel(
    "Mean decrease in validation AUC after permutation",
    fontsize=11
)

ax.set_ylabel(
    "Predictor",
    fontsize=11
)

ax.set_title(

    "Class-Weighted Gradient Boosting\n"
    "5-Fold Cross-Validated Permutation Importance",

    fontsize=14
)

ax.grid(
    axis="x",
    alpha=0.2
)

fig.tight_layout()

fig.savefig(

    permutation_plot_path,

    dpi=300,

    bbox_inches="tight"
)

plt.close(fig)

print(
    "\nPermutation importance plot saved:",
    permutation_plot_path
)


# ======================================================================
# 27. FIT FINAL MODEL USING ALL ELIGIBLE RESPONDENTS
#
# The CV analysis above estimates predictive performance.
#
# The full-data model below is fitted for interpretation and
# calculation of global SHAP feature importance.
#
# Do not use this full-data fit to estimate validation AUC.
# ======================================================================

print("\n============================================================")
print("FITTING FINAL CLASS-WEIGHTED GRADIENT BOOSTING MODEL")
print("============================================================")

final_model = clone(
    final_pipeline
)

final_model.fit(
    X,
    y
)

print("Final model fitted successfully.")


# ======================================================================
# 28. EXTRACT FITTED PREPROCESSOR AND MODEL
# ======================================================================

fitted_preprocessor = (
    final_model.named_steps["preprocess"]
)

fitted_gradient_boosting = (
    final_model.named_steps["model"]
)

X_processed = np.asarray(

    fitted_preprocessor.transform(X),

    dtype=float
)

if (
    X_processed.shape[1]
    != len(transformed_feature_names)
):

    raise RuntimeError(
        "Incorrect number of transformed predictors."
    )

if not np.isfinite(X_processed).all():

    raise RuntimeError(
        "Non-finite values remain after preprocessing."
    )

print(
    f"\nProcessed analytical data: "
    f"{X_processed.shape}"
)


# ======================================================================
# 29. EXTRACT CATEGORY ENCODING MAPPINGS
#
# Allows interpretation of categorical feature codes.
# ======================================================================

fitted_encoder = (

    fitted_preprocessor

    .named_transformers_["categorical"]

    .named_steps["encoder"]
)

fitted_categorical_imputer = (

    fitted_preprocessor

    .named_transformers_["categorical"]

    .named_steps["imputer"]
)

category_mapping_records = []

for variable_index, variable in enumerate(
    categorical_predictors
):

    categories = (
        fitted_encoder.categories_[variable_index]
    )

    imputed_category = (

        fitted_categorical_imputer

        .statistics_[variable_index]
    )

    for encoded_value, category in enumerate(
        categories
    ):

        category_mapping_records.append({

            "Variable":
                variable,

            "Encoded_Value":
                encoded_value,

            "Original_Category":
                str(category),

            "Imputation_Category":
                str(imputed_category)
        })

category_mapping = pd.DataFrame(
    category_mapping_records
)

print("\nCategory mapping example:")

print(
    category_mapping.loc[

        category_mapping["Variable"].isin([

            "cognitive_difficulty",
            "sex",
            "current_ecig"
        ])
    ].to_string(index=False)
)


# ======================================================================
# 30. SELECT RANDOM SHAP BACKGROUND AND EXPLANATION SAMPLES
#
# Both samples come from the original analytical population.
#
# Do NOT balance these samples artificially.
# ======================================================================

rng = np.random.default_rng(
    RANDOM_SEED
)

background_n = min(
    SHAP_BACKGROUND_SIZE,
    len(X_processed)
)

background_indices = rng.choice(

    len(X_processed),

    size=background_n,

    replace=False
)

available_indices = np.setdiff1d(

    np.arange(len(X_processed)),

    background_indices
)

shap_n = min(
    SHAP_SAMPLE_SIZE,
    len(available_indices)
)

if shap_n == 0:

    raise RuntimeError(
        "Insufficient observations for SHAP sampling."
    )

shap_indices = rng.choice(

    available_indices,

    size=shap_n,

    replace=False
)

X_background = X_processed[
    background_indices
]

X_shap = X_processed[
    shap_indices
]

y_shap = y.iloc[
    shap_indices
].to_numpy()

print("\n============================================================")
print("SHAP SAMPLE INFORMATION")
print("============================================================")

print(
    f"Background sample size: {len(X_background):,}"
)

print(
    f"SHAP explanation sample size: {len(X_shap):,}"
)

print(
    f"Depression prevalence in SHAP sample: "
    f"{y_shap.mean():.2%}"
)


# ======================================================================
# 31. DEFINE MODEL OUTPUT FUNCTION FOR SHAP
#
# Use the fitted model's actual decision function.
#
# Output = raw model score on the log-odds scale.
#
# Positive SHAP:
#   Pushes model toward depression classification.
#
# Negative SHAP:
#   Pushes model away from depression classification.
#
# These are NOT direct probability changes.
# ======================================================================

def predict_model_score(data):

    data = np.asarray(
        data,
        dtype=float
    )

    return (

        fitted_gradient_boosting

        .decision_function(data)

        .reshape(-1)
    )


# ======================================================================
# 32. CREATE MODEL-AGNOSTIC PERMUTATION SHAP EXPLAINER
#
# Avoid direct TreeExplainer because native categorical
# splits in histogram gradient boosting may not be handled
# correctly by some SHAP versions.
# ======================================================================

print("\n============================================================")
print("CREATING SHAP EXPLAINER")
print("============================================================")

masker = shap.maskers.Independent(

    X_background,

    max_samples=background_n
)

explainer = shap.Explainer(

    predict_model_score,

    masker,

    algorithm="permutation",

    feature_names=transformed_feature_names,

    seed=RANDOM_SEED
)

# Permutation SHAP requires at least:
# 2 * number of features + 1 model evaluations per cycle.

max_evaluations = (

    2 * len(transformed_feature_names) + 1

) * SHAP_PERMUTATION_CYCLES


# ======================================================================
# 33. CALCULATE SHAP VALUES
# ======================================================================

print("\n============================================================")
print("CALCULATING SHAP VALUES")
print("============================================================")

print(
    f"SHAP evaluation budget per observation: "
    f"{max_evaluations}"
)

shap_explanation = explainer(

    X_shap,

    max_evals=max_evaluations,

    batch_size=SHAP_BATCH_SIZE
)

shap_values = np.asarray(

    shap_explanation.values,

    dtype=float
)

if shap_values.shape != X_shap.shape:

    raise RuntimeError(
        f"Unexpected SHAP dimensions: "
        f"{shap_values.shape}"
    )

if not np.isfinite(shap_values).all():

    raise RuntimeError(
        "SHAP values contain non-finite values."
    )

print(
    f"\nSHAP calculation completed: "
    f"{shap_values.shape}"
)


# ======================================================================
# 34. VERIFY SHAP ADDITIVITY
#
# Baseline score + sum of SHAP contributions
# should reconstruct the model decision score.
# ======================================================================

base_values = np.asarray(

    shap_explanation.base_values,

    dtype=float
).reshape(-1)

if base_values.size == 1:

    base_values = np.repeat(

        base_values[0],

        len(X_shap)
    )

if base_values.size != len(X_shap):

    raise RuntimeError(
        "Unexpected SHAP base-value dimensions."
    )

reconstructed_scores = (

    base_values

    + shap_values.sum(axis=1)
)

actual_scores = predict_model_score(
    X_shap
)

additivity_error = np.abs(

    reconstructed_scores

    - actual_scores
)

max_additivity_error = float(
    additivity_error.max()
)

mean_additivity_error = float(
    additivity_error.mean()
)

print("\nSHAP additivity verification:")

print(
    f"Maximum absolute error: "
    f"{max_additivity_error:.8f}"
)

print(
    f"Mean absolute error: "
    f"{mean_additivity_error:.8f}"
)

if not np.allclose(

    reconstructed_scores,

    actual_scores,

    atol=1e-4,

    rtol=1e-4
):

    raise RuntimeError(

        "SHAP additivity verification failed. "
        "Do not interpret these SHAP values."
    )

print("SHAP additivity check: PASSED")


# ======================================================================
# 35. CALCULATE GLOBAL SHAP FEATURE IMPORTANCE
#
# Mean absolute SHAP value measures average contribution
# magnitude across the explanation sample.
# ======================================================================

shap_importance = pd.DataFrame({

    "Variable":
        transformed_feature_names,

    "Mean_Absolute_SHAP":
        np.abs(shap_values).mean(axis=0),

    "Mean_Signed_SHAP":
        shap_values.mean(axis=0),

    "SD_SHAP":
        shap_values.std(
            axis=0,
            ddof=1
        )
})

shap_importance = (

    shap_importance

    .sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    )

    .reset_index(drop=True)
)

shap_importance.insert(

    0,

    "SHAP_Rank",

    np.arange(
        1,
        len(shap_importance) + 1
    )
)

print("\n============================================================")
print("SHAP FEATURE IMPORTANCE")
print("============================================================")

print(

    shap_importance

    .head(TOP_N_FEATURES)

    .round(5)

    .to_string(index=False)
)


# ======================================================================
# 36. CREATE SHAP GLOBAL FEATURE IMPORTANCE BAR PLOT
# ======================================================================

shap_plot_data = (

    shap_importance

    .head(TOP_N_FEATURES)

    .sort_values(

        "Mean_Absolute_SHAP",

        ascending=True
    )
)

shap_plot_labels = (

    shap_plot_data["Variable"]

    .map(feature_labels)

    .fillna(shap_plot_data["Variable"])
)

fig, ax = plt.subplots(
    figsize=(11, 9)
)

bars = ax.barh(

    shap_plot_labels,

    shap_plot_data["Mean_Absolute_SHAP"],

    color="#E83E70",

    alpha=0.9
)

ax.bar_label(

    bars,

    fmt="%.3f",

    padding=4,

    fontsize=9
)

ax.set_xlabel(

    "Mean absolute SHAP value (log-odds scale)",

    fontsize=11
)

ax.set_title(

    "Class-Weighted Gradient Boosting\n"
    "Global SHAP Feature Importance",

    fontsize=14
)

ax.set_xlim(

    0,

    shap_plot_data[
        "Mean_Absolute_SHAP"
    ].max() * 1.18
)

ax.grid(

    axis="x",

    alpha=0.2
)

fig.tight_layout()

fig.savefig(

    shap_bar_path,

    dpi=300,

    bbox_inches="tight"
)

plt.close(fig)

print(
    "\nSHAP bar plot saved:",
    shap_bar_path
)


# ======================================================================
# 37. CREATE SHAP DISPLAY DATA
#
# Decode categorical values back to their original labels.
#
# Numeric values remain numeric.
#
# This prevents assigning a misleading high-to-low color
# ordering to nominal categorical variables.
# ======================================================================

shap_display = pd.DataFrame(

    X_shap,

    columns=transformed_feature_names
)

for variable_index, variable in enumerate(
    categorical_predictors
):

    categories = (

        fitted_encoder

        .categories_[variable_index]
    )

    code_mapping = {

        code:
            str(category)

        for code, category in enumerate(
            categories
        )
    }

    shap_display[variable] = (

        shap_display[variable]

        .astype(int)

        .map(code_mapping)

        .fillna("Unknown")

        .astype(object)
    )

# Create a second version containing descriptive labels
# for use in the beeswarm plot.

shap_display_labeled = (
    shap_display.copy()
)

shap_display_labeled.columns = (
    display_feature_names
)


# ======================================================================
# 38. CREATE SHAP BEESWARM SUMMARY PLOT
#
# Categorical predictors:
#   Displayed in gray rather than misleading ordinal colors.
#
# Numeric predictors:
#   Colored according to their actual numeric values.
# ======================================================================

plt.figure(
    figsize=(12, 10)
)

shap.summary_plot(

    shap_values,

    features=shap_display_labeled,

    feature_names=display_feature_names,

    plot_type="dot",

    max_display=TOP_N_FEATURES,

    show=False
)

ax = plt.gca()

ax.set_xlabel(

    "SHAP value (impact on model log-odds score)",

    fontsize=11
)

ax.set_title(

    "Class-Weighted Gradient Boosting\n"
    "SHAP Summary Plot",

    fontsize=14,

    pad=15
)

plt.tight_layout()

plt.savefig(

    shap_beeswarm_path,

    dpi=300,

    bbox_inches="tight"
)

plt.close("all")

print(
    "\nSHAP beeswarm plot saved:",
    shap_beeswarm_path
)


# ======================================================================
# 39. CATEGORY-LEVEL SHAP INTERPRETATION
#
# Calculate mean signed SHAP for each actual category.
#
# This allows interpretation of categorical variables such as:
#
#   cognitive_difficulty
#   sex
#   age_group
#   current_ecig
#   cost_barrier
#
# instead of relying on arbitrary ordinal encoding colors.
# ======================================================================

category_shap_records = []

for variable_index, variable in enumerate(
    categorical_predictors
):

    category_data = pd.DataFrame({

        "Category":
            shap_display[variable],

        "SHAP_Value":
            shap_values[:, variable_index]
    })

    category_summary = (

        category_data

        .groupby(
            "Category",
            as_index=False
        )

        .agg(

            Sample_N=(
                "SHAP_Value",
                "size"
            ),

            Mean_SHAP=(
                "SHAP_Value",
                "mean"
            ),

            Median_SHAP=(
                "SHAP_Value",
                "median"
            ),

            Mean_Absolute_SHAP=(
                "SHAP_Value",
                lambda values: np.abs(values).mean()
            )
        )
    )

    category_summary.insert(

        0,

        "Variable",

        variable
    )

    category_shap_records.append(
        category_summary
    )

category_shap_summary = pd.concat(

    category_shap_records,

    ignore_index=True
)

# Flag categories with small SHAP sample sizes

category_shap_summary[
    "Small_Sample_Flag"
] = (

    category_shap_summary["Sample_N"] < 10
)

print("\n============================================================")
print("SELECTED CATEGORY-LEVEL SHAP RESULTS")
print("============================================================")

selected_variables = [

    "cognitive_difficulty",
    "independent_difficulty",
    "sex",
    "age_group",
    "current_ecig",
    "cost_barrier"
]

print(

    category_shap_summary.loc[

        category_shap_summary["Variable"].isin(
            selected_variables
        )
    ]

    .round(4)

    .to_string(index=False)
)


# ======================================================================
# 40. CREATE COMBINED FEATURE IMPORTANCE RANKINGS
# ======================================================================

combined_importance = (

    permutation_summary

    .merge(

        shap_importance,

        on="Variable",

        how="inner",

        validate="one_to_one"
    )
)

combined_importance["Rank_Difference"] = (

    combined_importance["Permutation_Rank"]

    -

    combined_importance["SHAP_Rank"]
)

combined_importance["Display_Label"] = (

    combined_importance["Variable"]

    .map(feature_labels)
)

combined_importance = (

    combined_importance

    .sort_values(
        "Permutation_Rank"
    )

    .reset_index(drop=True)
)

rank_correlation = (

    combined_importance["Permutation_Rank"]

    .corr(
        combined_importance["SHAP_Rank"]
    )
)

print("\n============================================================")
print("COMBINED FEATURE IMPORTANCE")
print("============================================================")

print(

    combined_importance[

        [

            "Variable",

            "Permutation_Rank",

            "Mean_AUC_Decrease",

            "SHAP_Rank",

            "Mean_Absolute_SHAP"
        ]
    ]

    .head(TOP_N_FEATURES)

    .round(5)

    .to_string(index=False)
)

print(
    f"\nSpearman rank correlation: "
    f"{rank_correlation:.4f}"
)


# ======================================================================
# 41. CREATE COMPARISON PLOT OF IMPORTANCE RANKINGS
#
# Compare rankings rather than raw importance magnitudes,
# because permutation importance and SHAP use different units.
# ======================================================================

comparison_data = (

    combined_importance

    .head(TOP_N_FEATURES)

    .sort_values(
        "Permutation_Rank",
        ascending=False
    )
)

positions = np.arange(
    len(comparison_data)
)

fig, ax = plt.subplots(
    figsize=(11, 9)
)

ax.scatter(

    comparison_data["Permutation_Rank"],

    positions,

    color="#2878B5",

    s=55,

    label="Permutation importance"
)

ax.scatter(

    comparison_data["SHAP_Rank"],

    positions,

    color="#E83E70",

    s=55,

    label="SHAP importance"
)

for position, (_, row) in zip(

    positions,

    comparison_data.iterrows()
):

    ax.plot(

        [

            row["Permutation_Rank"],

            row["SHAP_Rank"]
        ],

        [

            position,

            position
        ],

        color="gray",

        alpha=0.4,

        linewidth=1
    )

ax.set_yticks(
    positions
)

ax.set_yticklabels(
    comparison_data["Display_Label"]
)

ax.set_xlabel(
    "Feature importance rank (1 = most important)"
)

ax.set_title(

    "Class-Weighted Gradient Boosting\n"
    "Permutation and SHAP Importance Rankings"
)

ax.set_xlim(

    0,

    len(predictors) + 1
)

ax.legend(
    loc="lower right"
)

ax.grid(

    axis="x",

    alpha=0.2
)

fig.tight_layout()

fig.savefig(

    comparison_plot_path,

    dpi=300,

    bbox_inches="tight"
)

plt.close(fig)


# ======================================================================
# 42. SAVE INDIVIDUAL SHAP VALUES
# ======================================================================

shap_values_table = pd.DataFrame(

    shap_values,

    columns=[

        f"SHAP_{variable}"

        for variable in transformed_feature_names
    ]
)

shap_values_table.insert(

    0,

    "Source_Row_Index",

    source_rows[shap_indices]
)

shap_values_table.insert(

    1,

    "Actual_Depression",

    y_shap
)

shap_values_table.insert(

    2,

    "Model_Probability",

    fitted_gradient_boosting.predict_proba(
        X_shap
    )[:, 1]
)

shap_values_table.insert(

    3,

    "Model_Decision_Score",

    actual_scores
)

shap_values_table.insert(

    4,

    "SHAP_Base_Value",

    base_values
)


# ======================================================================
# 43. CREATE ANALYSIS SETTINGS TABLE
# ======================================================================

analysis_settings = pd.DataFrame({

    "Setting": [

        "Model",
        "Analytical sample size",
        "Predictors",
        "Categorical predictors",
        "Numeric predictors",
        "Class weighting",
        "Learning rate",
        "Maximum iterations",
        "Maximum leaf nodes",
        "Actual iterations of final model",
        "Cross-validation folds",
        "Classification threshold",
        "Random seed",
        "Numeric imputation",
        "Categorical imputation",
        "Permutation importance scoring",
        "Permutation repeats",
        "Permutation validation sample size",
        "SHAP method",
        "SHAP output scale",
        "SHAP sample size",
        "SHAP background size",
        "SHAP permutation cycles",
        "SHAP maximum additivity error",
        "Importance rank correlation",
        "Scikit-learn version",
        "SHAP version"
    ],

    "Value": [

        "HistGradientBoostingClassifier",
        len(y),
        len(predictors),
        len(categorical_predictors),
        len(numeric_predictors),
        "Balanced",
        0.05,
        200,
        15,
        fitted_gradient_boosting.n_iter_,
        N_FOLDS,
        CLASSIFICATION_THRESHOLD,
        RANDOM_SEED,
        "Median",
        "Most frequent",
        "ROC AUC",
        N_PERMUTATION_REPEATS,
        (
            "Full validation fold"
            if PERMUTATION_SAMPLE_SIZE is None
            else PERMUTATION_SAMPLE_SIZE
        ),
        "Model-agnostic Permutation SHAP",
        "Raw decision score (log-odds)",
        len(X_shap),
        len(X_background),
        SHAP_PERMUTATION_CYCLES,
        max_additivity_error,
        rank_correlation,
        sklearn.__version__,
        shap.__version__
    ]
})


# ======================================================================
# 44. SAVE ALL RESULTS TO EXCEL
# ======================================================================

print("\n============================================================")
print("SAVING ALL RESULTS")
print("============================================================")

with pd.ExcelWriter(

    excel_path,

    engine="openpyxl"

) as writer:

    pooled_results.to_excel(

        writer,

        sheet_name="Pooled_OOF",

        index=False
    )

    fold_results.to_excel(

        writer,

        sheet_name="CV_Fold_Results",

        index=False
    )

    cv_summary.to_excel(

        writer,

        sheet_name="CV_Mean_SD",

        index=False
    )

    permutation_summary.to_excel(

        writer,

        sheet_name="Permutation_Importance",

        index=False
    )

    permutation_by_fold.to_excel(

        writer,

        sheet_name="Permutation_By_Fold",

        index=False
    )

    permutation_raw.to_excel(

        writer,

        sheet_name="Permutation_All_Repeats",

        index=False
    )

    shap_importance.to_excel(

        writer,

        sheet_name="SHAP_Importance",

        index=False
    )

    combined_importance.to_excel(

        writer,

        sheet_name="Combined_Importance",

        index=False
    )

    category_mapping.to_excel(

        writer,

        sheet_name="Category_Mapping",

        index=False
    )

    category_shap_summary.to_excel(

        writer,

        sheet_name="SHAP_By_Category",

        index=False
    )

    shap_values_table.to_excel(

        writer,

        sheet_name="Individual_SHAP_Values",

        index=False
    )

    missing_summary.to_excel(

        writer,

        sheet_name="Missingness",

        index=False
    )

    analysis_settings.to_excel(

        writer,

        sheet_name="Analysis_Settings",

        index=False
    )


# ======================================================================
# 45. FINAL ANALYSIS SUMMARY
# ======================================================================

print("\n============================================================")
print("FEATURE IMPORTANCE AND SHAP ANALYSIS COMPLETE")
print("============================================================")

print("\nFinal model:")
print("Class-weighted Gradient Boosting")

print(
    f"\nAnalytical sample: {len(y):,}"
)

print(
    f"Number of predictors: {len(predictors)}"
)

print(
    f"\nPooled CV AUC: "
    f"{pooled_metrics['AUC']:.4f}"
)

print(
    f"Pooled CV sensitivity: "
    f"{pooled_metrics['Sensitivity']:.4f}"
)

print(
    f"Pooled CV FNR: "
    f"{pooled_metrics['False_Negative_Rate']:.4f}"
)

print("\nTOP 10 PERMUTATION FEATURES:")

print(

    permutation_summary

    .head(10)

    .round(5)

    .to_string(index=False)
)

print("\nTOP 10 SHAP FEATURES:")

print(

    shap_importance

    .head(10)

    .round(5)

    .to_string(index=False)
)

print(
    f"\nImportance rank correlation: "
    f"{rank_correlation:.4f}"
)

print("\nFILES SAVED:")

print(f"\n1. {permutation_plot_path}")

print(f"\n2. {shap_bar_path}")

print(f"\n3. {shap_beeswarm_path}")

print(f"\n4. {comparison_plot_path}")

print(f"\n5. {excel_path}")

print("\n============================================================")
print("ANALYSIS SUCCESSFULLY COMPLETED")
print("============================================================")