from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results" / "revize"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 10, 20, 30, 40, 50, 60, 70, 80, 90]
EXTERNAL_SEED = 2026

# 1. Veri setini yükle

data, _ = arff.loadarff(
    DATA_DIR / "dataset_37_diabetes.arff"
)

df = pd.DataFrame(data)

df["class"] = df["class"].map({
    b"tested_negative": 0,
    b"tested_positive": 1
})

assert df["class"].notna().all()

df["class"] = df["class"].astype(int)

zero_columns = [
    "plas", "pres", "skin", "insu", "mass"
]

df[zero_columns] = df[zero_columns].replace(
    0, np.nan
)

feature_names = df.drop(
    columns="class"
).columns.to_numpy()

# 2. Revize deneylerdeki sabit dış test kümesi

df["_record_id"] = pd.util.hash_pandas_object(
    df.drop(columns="class"),
    index=False
)

conflicts = df.groupby("_record_id")["class"].nunique()

assert not (conflicts > 1).any()

unique_data = df.drop_duplicates(
    subset="_record_id"
).copy()

_, external = train_test_split(
    unique_data,
    test_size=0.20,
    stratify=unique_data["class"],
    random_state=EXTERNAL_SEED
)

external_ids = set(external["_record_id"])

# Önceki deneyin dış test kimliklerini doğrula

saved_external = pd.read_csv(
    RESULTS_DIR / "pima_external_ids.csv",
    dtype={"_record_id": "uint64"}
)

assert external_ids == set(
    saved_external["_record_id"]
), "Dış test kimlikleri önceki deneyle uyuşmuyor."

development = df[
    ~df["_record_id"].isin(external_ids)
].drop_duplicates(
    subset="_record_id"
).copy()

assert not (
    set(development["_record_id"]) & external_ids
)

records = []

print("=" * 70)
print("SELECTKBEST ÖZNİTELİK KONTROLÜ")
print("=" * 70)

# 3. Her seed için S0 ve S3 karşılaştırması

for seed in SEEDS:

    train, internal = train_test_split(
        development,
        test_size=0.20,
        stratify=development["class"],
        random_state=seed
    )

    X_train = train.drop(
        columns=["class", "_record_id"]
    ).to_numpy()

    X_internal = internal.drop(
        columns=["class", "_record_id"]
    ).to_numpy()

    y_train = train["class"].to_numpy()
    y_internal = internal["class"].to_numpy()

    # Her iki senaryoda KNN sızıntısız

    imputer = KNNImputer(n_neighbors=5)

    X_train = imputer.fit_transform(X_train)
    X_internal = imputer.transform(X_internal)

    # Her iki senaryoda ölçekleme sızıntısız

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_internal = scaler.transform(X_internal)

    # S0: Temiz öznitelik seçimi

    selector_clean = SelectKBest(
        score_func=f_classif,
        k=6
    )

    selector_clean.fit(
        X_train,
        y_train
    )

    clean_features = feature_names[
        selector_clean.get_support()
    ]

    # S3: Sızıntılı öznitelik seçimi

    selector_leaky = SelectKBest(
        score_func=f_classif,
        k=6
    )

    X_combined = np.concatenate(
        [X_train, X_internal],
        axis=0
    )

    y_combined = np.concatenate(
        [y_train, y_internal]
    )

    selector_leaky.fit(
        X_combined,
        y_combined
    )

    leaky_features = feature_names[
        selector_leaky.get_support()
    ]

    same_features = np.array_equal(
        clean_features,
        leaky_features
    )

    records.append({
        "Seed": seed,
        "S0 Features": ", ".join(clean_features),
        "S3 Features": ", ".join(leaky_features),
        "Same Features": same_features,
        "S0 F Scores": "; ".join(
            f"{name}={score:.6f}"
            for name, score in zip(
                feature_names,
                selector_clean.scores_
            )
        ),
        "S3 F Scores": "; ".join(
            f"{name}={score:.6f}"
            for name, score in zip(
                feature_names,
                selector_leaky.scores_
            )
        )
    })

    print(f"\nSeed: {seed}")
    print("S0:", ", ".join(clean_features))
    print("S3:", ", ".join(leaky_features))
    print("Aynı öznitelikler:", same_features)

# 4. Sonuçları kaydet

results = pd.DataFrame(records)

results.to_csv(
    RESULTS_DIR / "oznitelik_kontrolu.csv",
    index=False,
    encoding="utf-8-sig"
)

same_count = int(
    results["Same Features"].sum()
)

print("\n" + "=" * 70)
print("KONTROL TAMAMLANDI")
print("=" * 70)

print(
    f"Aynı özniteliklerin seçildiği seed: "
    f"{same_count}/{len(SEEDS)}"
)

print(
    "Farklı özniteliklerin seçildiği seed:",
    len(SEEDS) - same_count
)

print(
    "\nSonuç dosyası:",
    RESULTS_DIR / "oznitelik_kontrolu.csv"
)