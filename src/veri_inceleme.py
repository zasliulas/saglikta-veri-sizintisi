from pathlib import Path

import pandas as pd
import numpy as np
from scipy.io import arff

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
FIGURES_DIR = BASE_DIR / "figures" / "eda"
RESULTS_DIR = BASE_DIR / "results" / "eda"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300
})

COLORS = [
    "#234E70",
    "#C65D3B",
    "#548C78"
]


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Grafik oluşturuldu: {filename}")


def style_axis(ax):

    ax.set_axisbelow(True)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.25
    )


# ==========================================================
# 2. UCI CLEVELAND
# ==========================================================

uci_columns = [
    "age", "sex", "cp", "trestbps",
    "chol", "fbs", "restecg", "thalach",
    "exang", "oldpeak", "slope",
    "ca", "thal", "target"
]

df_uci = pd.read_csv(
    DATA_DIR / "processed.cleveland.data",
    names=uci_columns,
    na_values="?"
)

uci_original_target = (
    df_uci["target"].value_counts().sort_index()
)

df_uci["target"] = (
    df_uci["target"] > 0
).astype(int)

uci_missing = df_uci.isna().sum()

uci_missing = uci_missing[
    uci_missing > 0
]

print("\n" + "=" * 60)
print("1. UCI CLEVELAND")
print("=" * 60)

print("Veri boyutu:", df_uci.shape)

print(
    "Mükerrer kayıt:",
    df_uci.duplicated().sum()
)

print("\nOrijinal hedef dağılımı:")
print(uci_original_target)

print("\nİkili hedef dağılımı:")
print(df_uci["target"].value_counts().sort_index())

print("\nEksik değerler:")
print(uci_missing)


# ==========================================================
# 3. KAGGLE HEART DISEASE
# ==========================================================

df_kaggle = pd.read_csv(
    DATA_DIR / "heart.csv"
)

assert set(df_kaggle["target"].unique()) == {0, 1}

original_target = (
    df_kaggle["target"]
    .value_counts()
    .sort_index()
)

# Hedef kodlama düzeltmesi.
# Ham CSV dosyası değiştirilmez.

df_kaggle["target"] = (
    1 - df_kaggle["target"]
)

df_kaggle_unique = (
    df_kaggle.drop_duplicates()
    .reset_index(drop=True)
)

kaggle_total = len(df_kaggle)

kaggle_unique = len(df_kaggle_unique)

kaggle_duplicates = (
    kaggle_total - kaggle_unique
)

duplicate_rate = (
    kaggle_duplicates / kaggle_total * 100
)

print("\n" + "=" * 60)
print("2. KAGGLE HEART DISEASE")
print("=" * 60)

print("Toplam kayıt:", kaggle_total)

print("Benzersiz kayıt:", kaggle_unique)

print("Mükerrer kayıt:", kaggle_duplicates)

print(f"Mükerrer kayıt oranı: %{duplicate_rate:.2f}")

print("\nOrijinal hedef dağılımı:")
print(original_target)

print("\nDüzeltilmiş hedef dağılımı:")
print(df_kaggle["target"].value_counts().sort_index())

print("\nBenzersiz kayıtların hedef dağılımı:")
print(
    df_kaggle_unique["target"]
    .value_counts()
    .sort_index()
)


# ==========================================================
# 4. TARGET ENCODING COMPARISON
# ==========================================================

uci_comparison = (
    df_uci.groupby("target")[
        ["thalach", "oldpeak"]
    ]
    .mean()
    .reset_index()
)

uci_comparison["Dataset"] = "UCI Cleveland"

kaggle_comparison = (
    df_kaggle_unique.groupby("target")[
        ["thalach", "oldpeak"]
    ]
    .mean()
    .reset_index()
)

kaggle_comparison["Dataset"] = "Kaggle Heart"

target_comparison = pd.concat(
    [uci_comparison, kaggle_comparison],
    ignore_index=True
)

target_comparison = target_comparison[
    ["Dataset", "target", "thalach", "oldpeak"]
]

target_comparison.to_csv(
    RESULTS_DIR / "hedef_kodlama_karsilastirmasi.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nHedef kodlama karşılaştırması:")

print(target_comparison.to_string(index=False))


# ==========================================================
# 5. PIMA INDIANS DIABETES
# ==========================================================

pima_data, _ = arff.loadarff(
    DATA_DIR / "dataset_37_diabetes.arff"
)

df_pima = pd.DataFrame(pima_data)

df_pima["class"] = df_pima["class"].map({
    b"tested_negative": 0,
    b"tested_positive": 1
})

assert df_pima["class"].notna().all()

df_pima["class"] = df_pima["class"].astype(int)

biological_columns = [
    "plas",
    "pres",
    "skin",
    "insu",
    "mass"
]

pima_zero_counts = (
    df_pima[biological_columns] == 0
).sum()

pima_zero_percentages = (
    pima_zero_counts / len(df_pima) * 100
)

print("\n" + "=" * 60)
print("3. PIMA INDIANS DIABETES")
print("=" * 60)

print("Veri boyutu:", df_pima.shape)

print(
    "Mükerrer kayıt:",
    df_pima.duplicated().sum()
)

print("\nHedef dağılımı:")
print(df_pima["class"].value_counts().sort_index())

print("\nEksik kabul edilen sıfır ölçümleri:")

for column in biological_columns:

    print(
        f"{column}: "
        f"{pima_zero_counts[column]} "
        f"(%{pima_zero_percentages[column]:.2f})"
    )


# ==========================================================
# 6. DATASET SUMMARY
# ==========================================================

datasets = [
    ("UCI Cleveland", df_uci, "target"),
    ("Kaggle Heart", df_kaggle, "target"),
    (
        "Kaggle Heart (Unique)",
        df_kaggle_unique,
        "target"
    ),
    ("Pima Diabetes", df_pima, "class")
]

summary_records = []

for name, dataset, target in datasets:

    summary_records.append({

        "Dataset": name,

        "Rows": len(dataset),

        "Features": dataset.shape[1] - 1,

        "Duplicate Rows": int(
            dataset.duplicated().sum()
        ),

        "Missing Values": int(
            dataset.isna().sum().sum()
        ),

        "Class 0": int(
            (dataset[target] == 0).sum()
        ),

        "Class 1": int(
            (dataset[target] == 1).sum()
        ),

        "Class 1 Rate": (
            (dataset[target] == 1).mean() * 100
        )
    })

summary = pd.DataFrame(summary_records)

summary.to_csv(
    RESULTS_DIR / "veri_seti_ozeti.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nVeri seti özeti:")

print(summary.to_string(index=False))


# ==========================================================
# 7. FIGURE 1 - CLASS DISTRIBUTIONS
# ==========================================================

fig, ax = plt.subplots(figsize=(9, 5))

labels = [
    "Cleveland",
    "Kaggle\n(Tüm kayıtlar)",
    "Kaggle\n(Benzersiz)",
    "Pima"
]

class_zero = summary["Class 0"].to_numpy()

class_one = summary["Class 1"].to_numpy()

x = np.arange(len(labels))

width = 0.32

bars1 = ax.bar(
    x - width / 2,
    class_zero,
    width,
    color=COLORS[0],
    label="Negatif sınıf (0)"
)

bars2 = ax.bar(
    x + width / 2,
    class_one,
    width,
    color=COLORS[1],
    label="Pozitif sınıf (1)"
)

ax.bar_label(
    bars1,
    padding=3,
    fontsize=9
)

ax.bar_label(
    bars2,
    padding=3,
    fontsize=9
)

ax.set_xticks(x)
ax.set_xticklabels(labels)

ax.set_ylabel("Kayıt sayısı")

ax.set_title(
    "Veri Setlerinin Hedef Sınıf Dağılımları"
)

ax.set_ylim(
    0,
    max(class_zero.max(), class_one.max()) * 1.20
)

ax.legend()

style_axis(ax)

save_figure(
    fig,
    "01_sinif_dagilimlari.png"
)


# ==========================================================
# 8. FIGURE 2 - KAGGLE DUPLICATE RECORDS
# ==========================================================

fig, ax = plt.subplots(figsize=(7, 5))

values = [
    kaggle_unique,
    kaggle_duplicates
]

labels = [
    "Benzersiz kayıt",
    "Mükerrer kayıt"
]

bars = ax.bar(
    labels,
    values,
    color=[COLORS[0], COLORS[1]],
    width=0.50
)

bar_labels = [
    f"{value}\n(%{value / kaggle_total * 100:.2f})"
    for value in values
]

ax.bar_label(
    bars,
    labels=bar_labels,
    padding=5,
    fontsize=11
)

ax.set_ylabel("Kayıt sayısı")

ax.set_title(
    "Kaggle Heart: Benzersiz ve Mükerrer Kayıtlar"
)

ax.set_ylim(0, max(values) * 1.25)

style_axis(ax)

save_figure(
    fig,
    "02_kaggle_mukerrer_kayitlar.png"
)


# ==========================================================
# 9. FIGURE 3 - CLEVELAND MISSING VALUES
# ==========================================================

fig, ax = plt.subplots(figsize=(7, 5))

bars = ax.bar(
    uci_missing.index,
    uci_missing.values,
    color=COLORS[0],
    width=0.45
)

ax.bar_label(
    bars,
    padding=4,
    fontsize=11
)

ax.set_ylabel("Eksik değer sayısı")
ax.set_xlabel("Öznitelik")

ax.set_title(
    "UCI Cleveland: Eksik Değer Dağılımı"
)

ax.set_ylim(
    0,
    max(1, uci_missing.max()) * 1.4
)

ax.yaxis.set_major_locator(
    MaxNLocator(integer=True)
)

style_axis(ax)

save_figure(
    fig,
    "03_cleveland_eksik_degerler.png"
)


# ==========================================================
# 10. FIGURE 4 - PIMA ZERO VALUES
# ==========================================================

pima_labels = {
    "plas": "Glukoz",
    "pres": "Kan basıncı",
    "skin": "Deri kalınlığı",
    "insu": "İnsülin",
    "mass": "Vücut kitle indeksi"
}

pima_sorted = pima_zero_counts.sort_values(
    ascending=False
)

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.barh(
    [
        pima_labels[column]
        for column in pima_sorted.index
    ],
    pima_sorted.values,
    color=COLORS[1]
)

ax.invert_yaxis()

bar_labels = [
    f"{value} (%{value / len(df_pima) * 100:.1f})"
    for value in pima_sorted.values
]

ax.bar_label(
    bars,
    labels=bar_labels,
    padding=5,
    fontsize=10
)

ax.set_xlabel("Sıfır değer içeren kayıt sayısı")

ax.set_title(
    "Pima Diabetes: Eksik Kabul Edilen Sıfır Ölçümleri"
)

ax.set_xlim(
    0,
    pima_sorted.max() * 1.35
)

ax.set_axisbelow(True)

ax.grid(
    axis="x",
    linestyle="--",
    alpha=0.25
)

save_figure(
    fig,
    "04_pima_eksik_olcumler.png"
)


# ==========================================================
# 11. SAVE MISSING VALUE STATISTICS
# ==========================================================

uci_missing.to_csv(
    RESULTS_DIR / "cleveland_eksik_degerler.csv",
    header=["Missing Count"],
    encoding="utf-8-sig"
)

pima_missing_summary = pd.DataFrame({

    "Zero Count": pima_zero_counts,

    "Zero Percentage": pima_zero_percentages

})

pima_missing_summary.to_csv(
    RESULTS_DIR / "pima_eksik_olcumler.csv",
    encoding="utf-8-sig"
)


# ==========================================================
# 12. COMPLETION
# ==========================================================

print("\n" + "=" * 60)
print("VERİ İNCELEME VE EDA TAMAMLANDI")
print("=" * 60)

print("\nGrafik klasörü:")
print(FIGURES_DIR)

print("\nİstatistik klasörü:")
print(RESULTS_DIR)

print(
    "\nOluşturulan PNG sayısı:",
    len(list(FIGURES_DIR.glob("*.png")))
)

print(
    "Oluşturulan CSV sayısı:",
    len(list(RESULTS_DIR.glob("*.csv")))
)

print("\nHam veri dosyaları değiştirilmedi.")