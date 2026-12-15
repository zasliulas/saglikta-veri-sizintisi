from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
    recall_score
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results" / "revize"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 10, 20, 30, 40, 50, 60, 70, 80, 90]

EXTERNAL_SEED = 2026
TEST_SIZE = 0.20

METRICS = [
    "Accuracy",
    "ROC-AUC",
    "F1-Score",
    "Recall"
]

records = []
audit_records = []


# ==========================================================
# 2. MODELS AND METRICS
# ==========================================================

def get_models(seed):
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=seed
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=seed
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            random_state=seed
        )
    }


def calculate_metrics(model, X, y):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "Accuracy": accuracy_score(y, predictions),

        "ROC-AUC": roc_auc_score(y, probabilities),

        "F1-Score": f1_score(
            y, predictions, zero_division=0
        ),

        "Recall": recall_score(
            y, predictions, zero_division=0
        )
    }


def save_evaluation(
    dataset,
    scenario,
    model_name,
    seed,
    test_type,
    metrics
):

    records.append({
        "Dataset": dataset,
        "Scenario": scenario,
        "Model": model_name,
        "Seed": seed,
        "Test": test_type,
        **metrics
    })


# ==========================================================
# 3. DATA LOADING
# ==========================================================

heart_columns = [
    "age", "sex", "cp", "trestbps",
    "chol", "fbs", "restecg", "thalach",
    "exang", "oldpeak", "slope", "ca",
    "thal", "target"
]


# Cleveland

df_uci = pd.read_csv(
    DATA_DIR / "processed.cleveland.data",
    names=heart_columns,
    na_values="?"
)

df_uci["target"] = (
    df_uci["target"] > 0
).astype(int)

X_uci = df_uci.drop(columns="target")
y_uci = df_uci["target"]


# Kaggle

df_kaggle = pd.read_csv(
    DATA_DIR / "heart.csv"
)

# Correct reversed target encoding.
# 0 = Healthy, 1 = Disease

assert set(df_kaggle["target"].unique()) == {0, 1}

df_kaggle["target"] = (
    1 - df_kaggle["target"]
)

print("\nCorrected Kaggle class distribution:")
print(df_kaggle["target"].value_counts())


# Pima

data_pima, _ = arff.loadarff(
    DATA_DIR / "dataset_37_diabetes.arff"
)

df_pima = pd.DataFrame(data_pima)

df_pima["class"] = df_pima["class"].map({
    b"tested_negative": 0,
    b"tested_positive": 1
})

assert df_pima["class"].notna().all()

df_pima["class"] = df_pima["class"].astype(int)

zero_columns = [
    "plas", "pres", "skin", "insu", "mass"
]

df_pima[zero_columns] = (
    df_pima[zero_columns].replace(0, np.nan)
)


# ==========================================================
# 4. FIXED EXTERNAL TEST
# ==========================================================

def feature_ids(df, target_column):

    return pd.util.hash_pandas_object(
        df.drop(columns=target_column),
        index=False
    )


def create_external_split(df, target_column):

    data = df.copy()

    data["_record_id"] = feature_ids(
        data, target_column
    )

    # Check whether identical features have
    # conflicting target values.

    conflicts = (
        data.groupby("_record_id")[target_column]
        .nunique()
    )

    if (conflicts > 1).any():
        raise ValueError(
            "Identical features with conflicting labels found."
        )

    unique_data = data.drop_duplicates(
        subset="_record_id"
    ).copy()

    _, external = train_test_split(
        unique_data,
        test_size=TEST_SIZE,
        stratify=unique_data[target_column],
        random_state=EXTERNAL_SEED
    )

    external_ids = set(external["_record_id"])

    development = data[
        ~data["_record_id"].isin(external_ids)
    ].copy()

    development_ids = set(
        development["_record_id"]
    )

    assert not (
        development_ids & external_ids
    ), "External test overlap detected."

    return development, external.copy()


kaggle_dev, kaggle_external = create_external_split(
    df_kaggle,
    "target"
)

pima_dev, pima_external = create_external_split(
    df_pima,
    "class"
)

print("\nFixed external test sizes:")

print("Kaggle development:", len(kaggle_dev))
print("Kaggle external:", len(kaggle_external))

print("Pima development:", len(pima_dev))
print("Pima external:", len(pima_external))


# Save fixed external record identifiers.

for name, external in [
    ("kaggle", kaggle_external),
    ("pima", pima_external)
]:

    external[["_record_id"]].to_csv(
        RESULTS_DIR / f"{name}_external_ids.csv",
        index=False
    )


def split_xy(df, target_column):

    X = df.drop(
        columns=[target_column, "_record_id"],
        errors="ignore"
    )

    y = df[target_column]

    return X, y


# ==========================================================
# 5. CLEVELAND BASELINE
# ==========================================================

def run_cleveland(seed):

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X_uci,
            y_uci,
            test_size=TEST_SIZE,
            stratify=y_uci,
            random_state=seed
        )
    )

    for model_name, clf in get_models(seed).items():

        pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="median"
            )),
            ("scaler", StandardScaler()),
            ("model", clf)
        ])

        pipeline.fit(X_train, y_train)

        save_evaluation(
            "UCI Cleveland",
            "Clean Baseline",
            model_name,
            seed,
            "Internal",
            calculate_metrics(
                pipeline, X_test, y_test
            )
        )


# ==========================================================
# 6. KAGGLE DUPLICATION LEAKAGE
# ==========================================================

def run_kaggle(seed):

    X_external, y_external = split_xy(
        kaggle_external,
        "target"
    )

    scenarios = {
        "Duplicate Leakage": kaggle_dev,

        "Clean Baseline": (
            kaggle_dev.drop_duplicates(
                subset="_record_id"
            )
        )
    }

    for scenario, dataset in scenarios.items():

        train, internal = train_test_split(
            dataset,
            test_size=TEST_SIZE,
            stratify=dataset["target"],
            random_state=seed
        )

        train_ids = set(train["_record_id"])

        internal_ids = set(
            internal["_record_id"]
        )

        external_ids = set(
            kaggle_external["_record_id"]
        )

        overlap = train_ids & internal_ids

        assert not (train_ids & external_ids)
        assert not (internal_ids & external_ids)

        if scenario == "Clean Baseline":
            assert not overlap

        overlap_rows = internal[
            "_record_id"
        ].isin(train_ids).sum()

        audit_records.append({
            "Dataset": "Kaggle Heart",
            "Scenario": scenario,
            "Seed": seed,
            "Train Size": len(train),
            "Internal Size": len(internal),
            "External Size": len(kaggle_external),
            "Internal Overlap Groups": len(overlap),
            "Internal Overlap Rows": overlap_rows,
            "Internal Overlap Rate": (
                overlap_rows / len(internal)
            ),
            "External Overlap": 0
        })

        X_train, y_train = split_xy(
            train, "target"
        )

        X_internal, y_internal = split_xy(
            internal, "target"
        )

        for model_name, clf in get_models(seed).items():

            pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("model", clf)
            ])

            pipeline.fit(X_train, y_train)

            internal_metrics = calculate_metrics(
                pipeline,
                X_internal,
                y_internal
            )

            external_metrics = calculate_metrics(
                pipeline,
                X_external,
                y_external
            )

            save_evaluation(
                "Kaggle Heart",
                scenario,
                model_name,
                seed,
                "Internal",
                internal_metrics
            )

            save_evaluation(
                "Kaggle Heart",
                scenario,
                model_name,
                seed,
                "External",
                external_metrics
            )


# ==========================================================
# 7. PIMA COMPONENT-WISE LEAKAGE
# ==========================================================

PIMA_SCENARIOS = {

    "S0 Clean Baseline": set(),

    "S1 KNN Leakage": {
        "imputer"
    },

    "S2 Scaling Leakage": {
        "scaler"
    },

    "S3 Selection Leakage": {
        "selector"
    },

    "S4 Combined Leakage": {
        "imputer",
        "scaler",
        "selector"
    }
}


def pima_preprocess(
    X_train,
    X_internal,
    X_external,
    y_train,
    y_internal,
    leaky_steps
):

    X_train = X_train.to_numpy().copy()
    X_internal = X_internal.to_numpy().copy()
    X_external = X_external.to_numpy().copy()

    steps = [
        (
            "imputer",
            KNNImputer(n_neighbors=5)
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "selector",
            SelectKBest(f_classif, k=6)
        )
    ]

    for step_name, transformer in steps:

        if step_name in leaky_steps:

            # Deliberately include internal test
            # information in this component.

            fit_X = np.concatenate(
                [X_train, X_internal],
                axis=0
            )

            fit_y = np.concatenate(
                [y_train, y_internal]
            )

        else:

            # Learn only from training data.

            fit_X = X_train
            fit_y = y_train

        if step_name == "selector":

            transformer.fit(fit_X, fit_y)

        else:

            transformer.fit(fit_X)

        X_train = transformer.transform(X_train)

        X_internal = transformer.transform(
            X_internal
        )

        X_external = transformer.transform(
            X_external
        )

    return X_train, X_internal, X_external


def run_pima(seed):

    development = pima_dev.drop_duplicates(
        subset="_record_id"
    )

    train, internal = train_test_split(
        development,
        test_size=TEST_SIZE,
        stratify=development["class"],
        random_state=seed
    )

    train_ids = set(train["_record_id"])
    internal_ids = set(internal["_record_id"])

    external_ids = set(
        pima_external["_record_id"]
    )

    assert not (train_ids & internal_ids)
    assert not (train_ids & external_ids)
    assert not (internal_ids & external_ids)

    X_train, y_train = split_xy(
        train, "class"
    )

    X_internal, y_internal = split_xy(
        internal, "class"
    )

    X_external, y_external = split_xy(
        pima_external, "class"
    )

    for scenario, leaky_steps in PIMA_SCENARIOS.items():

        X_tr, X_in, X_ex = pima_preprocess(
            X_train,
            X_internal,
            X_external,
            y_train,
            y_internal,
            leaky_steps
        )

        for model_name, clf in get_models(seed).items():

            clf.fit(X_tr, y_train)

            internal_metrics = calculate_metrics(
                clf, X_in, y_internal
            )

            external_metrics = calculate_metrics(
                clf, X_ex, y_external
            )

            save_evaluation(
                "Pima Diabetes",
                scenario,
                model_name,
                seed,
                "Internal",
                internal_metrics
            )

            save_evaluation(
                "Pima Diabetes",
                scenario,
                model_name,
                seed,
                "External",
                external_metrics
            )


# ==========================================================
# 8. RUN ALL EXPERIMENTS
# ==========================================================

print("\nRevised experiments started.\n")

for index, seed in enumerate(SEEDS, start=1):

    print(
        f"[{index}/{len(SEEDS)}] "
        f"Running seed: {seed}"
    )

    run_cleveland(seed)
    run_kaggle(seed)
    run_pima(seed)


# ==========================================================
# 9. SAVE RAW RESULTS
# ==========================================================

df_results = pd.DataFrame(records)

df_results.to_csv(
    RESULTS_DIR / "revize_tum_sonuclar.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(audit_records).to_csv(
    RESULTS_DIR / "sizinti_kontrolu.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================================
# 10. MEAN AND STANDARD DEVIATION
# ==========================================================

group_columns = [
    "Dataset",
    "Scenario",
    "Model",
    "Test"
]

summary = (
    df_results.groupby(
        group_columns,
        sort=False
    )[METRICS]
    .agg(["mean", "std"])
)

summary_numeric = summary.copy()

summary_numeric.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary_numeric.columns
]

summary_numeric.to_csv(
    RESULTS_DIR / "revize_ozet_sayisal.csv",
    encoding="utf-8-sig"
)

summary_formatted = pd.DataFrame(
    index=summary.index
)

for metric in METRICS:

    summary_formatted[metric] = (

        summary[(metric, "mean")].map(
            "{:.4f}".format
        )

        + " ± " +

        summary[(metric, "std")].map(
            "{:.4f}".format
        )
    )

summary_formatted.to_csv(
    RESULTS_DIR / "revize_ozet_tablo.csv",
    encoding="utf-8-sig"
)


# ==========================================================
# 11. PERFORMANCE INFLATION
# ==========================================================

paired = df_results.pivot(
    index=[
        "Dataset",
        "Scenario",
        "Model",
        "Seed"
    ],
    columns="Test",
    values=METRICS
)

inflation = pd.DataFrame(
    index=paired.index
)

for metric in METRICS:

    inflation[f"{metric}_Delta"] = (

        paired[(metric, "Internal")]

        - paired[(metric, "External")]
    )

inflation = inflation.dropna().reset_index()

inflation.to_csv(
    RESULTS_DIR / "performans_sismesi.csv",
    index=False,
    encoding="utf-8-sig"
)

delta_columns = [
    f"{metric}_Delta"
    for metric in METRICS
]

inflation_summary = (
    inflation.groupby([
        "Dataset",
        "Scenario",
        "Model"
    ])[delta_columns]
    .agg(["mean", "std"])
)

inflation_summary.to_csv(
    RESULTS_DIR / "sisme_ozet_tablo.csv",
    encoding="utf-8-sig"
)


# ==========================================================
# 12. PIMA MATCHED COMPONENT EFFECTS
# ==========================================================

pima_results = df_results[
    df_results["Dataset"] == "Pima Diabetes"
].copy()

baseline = pima_results[
    pima_results["Scenario"] == "S0 Clean Baseline"
]

effects = pima_results[
    pima_results["Scenario"] != "S0 Clean Baseline"
].merge(
    baseline[["Model", "Seed", "Test"] + METRICS],
    on=["Model", "Seed", "Test"],
    suffixes=("_Scenario", "_Baseline"),
    validate="many_to_one"
)

for metric in METRICS:

    effects[f"{metric}_Effect"] = (

        effects[f"{metric}_Scenario"]

        - effects[f"{metric}_Baseline"]
    )

effects.to_csv(
    RESULTS_DIR / "pima_bilesen_etkileri.csv",
    index=False,
    encoding="utf-8-sig"
)

effect_columns = [
    f"{metric}_Effect"
    for metric in METRICS
]

effects.groupby([
    "Scenario",
    "Model",
    "Test"
])[effect_columns].agg(
    ["mean", "std"]
).to_csv(
    RESULTS_DIR / "pima_bilesen_ozet.csv",
    encoding="utf-8-sig"
)


# ==========================================================
# 13. FINAL OUTPUT
# ==========================================================

print("\n" + "=" * 70)
print("REVISED EXPERIMENTS COMPLETED")
print("=" * 70)

print("\nTotal evaluations:", len(df_results))

print("\nSummary:")
print(summary_formatted.to_string())

print("\nPerformance inflation summary:")
print(inflation_summary.to_string())

print("\nResults directory:")
print(RESULTS_DIR)