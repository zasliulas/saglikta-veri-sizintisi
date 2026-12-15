from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================================
# 1. PATHS AND CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results" / "revize"
FIGURES_DIR = BASE_DIR / "figures" / "revize"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.unicode_minus": False
})

MODELS = [
    "Logistic Regression",
    "Random Forest",
    "Gradient Boosting"
]

MODEL_LABELS = ["LR", "RF", "GB"]

SEEDS = [42, 10, 20, 30, 40, 50, 60, 70, 80, 90]

METRICS = [
    "Accuracy",
    "ROC-AUC",
    "F1-Score",
    "Recall"
]

METRIC_LABELS = [
    "Doğruluk",
    "ROC-AUC",
    "F1",
    "Recall"
]

SCENARIOS = [
    "S0 Clean Baseline",
    "S1 KNN Leakage",
    "S2 Scaling Leakage",
    "S3 Selection Leakage",
    "S4 Combined Leakage"
]

SCENARIO_LABELS = [
    "S0\nTemiz",
    "S1\nKNN",
    "S2\nÖlçekleme",
    "S3\nÖznitelik",
    "S4\nBirleşik"
]

COLORS = [
    "#234E70",
    "#C65D3B",
    "#548C78",
    "#827397"
]


# ==========================================================
# 2. LOAD RESULTS
# ==========================================================

df = pd.read_csv(
    RESULTS_DIR / "revize_tum_sonuclar.csv"
)

audit = pd.read_csv(
    RESULTS_DIR / "sizinti_kontrolu.csv"
)

inflation = pd.read_csv(
    RESULTS_DIR / "performans_sismesi.csv"
)

effects = pd.read_csv(
    RESULTS_DIR / "pima_bilesen_etkileri.csv"
)

assert len(df) == 450, (
    "Beklenen değerlendirme sayısı 450."
)

assert df[METRICS].notna().all().all(), (
    "Eksik metrik değeri bulundu."
)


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
# 3. FIGURE 1 - KAGGLE RECORD OVERLAP
# ==========================================================

fig, ax = plt.subplots(figsize=(9, 5))

leaky_audit = audit[
    audit["Scenario"] == "Duplicate Leakage"
].set_index("Seed").reindex(SEEDS)

clean_audit = audit[
    audit["Scenario"] == "Clean Baseline"
].set_index("Seed").reindex(SEEDS)

leaky_rates = (
    leaky_audit["Internal Overlap Rate"] * 100
)

clean_rates = (
    clean_audit["Internal Overlap Rate"] * 100
)

x = np.arange(len(SEEDS))

bars = ax.bar(
    x,
    leaky_rates,
    width=0.58,
    color=COLORS[1],
    label="Sızıntılı akış"
)

ax.plot(
    x,
    clean_rates,
    marker="o",
    color=COLORS[0],
    label="Temiz akış"
)

ax.axhline(
    leaky_rates.mean(),
    color="#555555",
    linestyle="--",
    label=f"Ortalama: %{leaky_rates.mean():.2f}"
)

ax.bar_label(
    bars,
    fmt="%.1f",
    padding=3,
    fontsize=8
)

ax.set_xticks(x)
ax.set_xticklabels(SEEDS)

ax.set_xlabel("Rastgele seed")
ax.set_ylabel("Kayıt çakışma oranı (%)")

ax.set_title(
    "Kaggle Heart: Eğitim ve İç Test Kayıtlarının Çakışması"
)

ax.set_ylim(0, 115)

ax.legend(loc="lower center", ncol=3)

style_axis(ax)

save_figure(
    fig,
    "01_kaggle_kayit_cakismasi.png"
)


# ==========================================================
# 4. FIGURE 2 - KAGGLE INTERNAL VS EXTERNAL
# ==========================================================

kaggle = df[
    (df["Dataset"] == "Kaggle Heart") &
    (df["Scenario"] == "Duplicate Leakage")
]

fig, ax = plt.subplots(figsize=(8, 5))

x = np.arange(len(MODELS))
width = 0.32

for i, test_type in enumerate([
    "Internal",
    "External"
]):

    subset = kaggle[
        kaggle["Test"] == test_type
    ]

    stats = (
        subset.groupby("Model")["Accuracy"]
        .agg(["mean", "std"])
        .reindex(MODELS)
        * 100
    )

    label = (
        "Sızıntılı iç test"
        if test_type == "Internal"
        else "Sabit dış test"
    )

    bars = ax.bar(
        x + (i - 0.5) * width,
        stats["mean"],
        width,
        yerr=stats["std"],
        capsize=4,
        color=COLORS[i],
        label=label
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=8,
        fontsize=9
    )

ax.set_xticks(x)
ax.set_xticklabels(MODEL_LABELS)

ax.set_xlabel("Sınıflandırma algoritması")
ax.set_ylabel("Ortalama doğruluk (%)")

ax.set_title(
    "Kaggle Heart: Aynı Modelin İç ve Dış Test Başarımı"
)

ax.set_ylim(0, 115)

ax.legend(loc="lower center", ncol=2)

style_axis(ax)

save_figure(
    fig,
    "02_kaggle_ic_dis_test.png"
)


# ==========================================================
# 5. FIGURE 3 - KAGGLE METRIC DIFFERENCES
# ==========================================================

kaggle_delta = inflation[
    (inflation["Dataset"] == "Kaggle Heart") &
    (inflation["Scenario"] == "Duplicate Leakage")
]

fig, ax = plt.subplots(figsize=(9, 5))

x = np.arange(len(MODELS))
width = 0.18

for i, metric in enumerate(METRICS):

    values = (
        kaggle_delta.groupby("Model")[
            f"{metric}_Delta"
        ]
        .mean()
        .reindex(MODELS)
        * 100
    )

    bars = ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        color=COLORS[i],
        label=METRIC_LABELS[i]
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=3,
        fontsize=8
    )

ax.axhline(
    0,
    color="black",
    linewidth=0.8
)

ax.set_xticks(x)
ax.set_xticklabels(MODEL_LABELS)

ax.set_xlabel("Sınıflandırma algoritması")

ax.set_ylabel(
    "İç test - dış test farkı (yüzde puan)"
)

ax.set_title(
    "Kaggle Heart: Performans Metriklerindeki Farklar"
)

ax.set_ylim(-6, 33)

ax.legend(ncol=4, loc="upper left")

style_axis(ax)

save_figure(
    fig,
    "03_kaggle_metrik_farklari.png"
)


# ==========================================================
# 6. FIGURE 4 - PIMA COMPONENT EFFECTS
# ==========================================================

pima_effects = effects[
    effects["Test"] == "Internal"
]

fig, ax = plt.subplots(figsize=(9, 5))

x = np.arange(4)
width = 0.23

for i, model in enumerate(MODELS):

    subset = pima_effects[
        pima_effects["Model"] == model
    ]

    values = (
        subset.groupby("Scenario")[
            "Accuracy_Effect"
        ]
        .mean()
        .reindex(SCENARIOS[1:])
        * 100
    )

    bars = ax.bar(
        x + (i - 1) * width,
        values,
        width,
        color=COLORS[i],
        label=MODEL_LABELS[i]
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
        fontsize=8
    )

ax.axhline(
    0,
    color="black",
    linewidth=0.8
)

ax.set_xticks(x)

ax.set_xticklabels([
    "KNN",
    "Ölçekleme",
    "Öznitelik seçimi",
    "Birleşik"
])

ax.set_ylabel(
    "Temiz referansa göre fark (yüzde puan)"
)

ax.set_xlabel("Sızıntı mekanizması")

ax.set_title(
    "Pima Diabetes: Ön İşleme Bileşenlerinin "
    "Doğruluğa Etkisi"
)

ax.set_ylim(-0.6, 2.1)

ax.legend(ncol=3)

style_axis(ax)

save_figure(
    fig,
    "04_pima_bilesen_etkileri.png"
)


# ==========================================================
# 7. FIGURE 5 - PIMA INTERNAL AND EXTERNAL
# ==========================================================

pima = df[
    df["Dataset"] == "Pima Diabetes"
]

fig, axes = plt.subplots(
    1,
    3,
    figsize=(13, 5),
    sharey=True
)

x = np.arange(len(SCENARIOS))
width = 0.35

for ax, model, model_label in zip(
    axes, MODELS, MODEL_LABELS
):

    model_data = pima[
        pima["Model"] == model
    ]

    for i, test_type in enumerate([
        "Internal",
        "External"
    ]):

        subset = model_data[
            model_data["Test"] == test_type
        ]

        stats = (
            subset.groupby("Scenario")["Accuracy"]
            .agg(["mean", "std"])
            .reindex(SCENARIOS)
            * 100
        )

        ax.bar(
            x + (i - 0.5) * width,
            stats["mean"],
            width,
            yerr=stats["std"],
            capsize=2,
            color=COLORS[i],
            label=(
                "İç test"
                if i == 0
                else "Dış test"
            )
        )

    ax.set_title(model_label)

    ax.set_xticks(x)
    ax.set_xticklabels(
        SCENARIO_LABELS,
        fontsize=8
    )

    ax.set_ylim(0, 100)

    style_axis(ax)

axes[0].set_ylabel(
    "Ortalama doğruluk (%)"
)

axes[0].legend(loc="lower left")

fig.suptitle(
    "Pima Diabetes: Beş Deney Senaryosunda "
    "İç ve Dış Test Başarımı",
    fontweight="bold"
)

save_figure(
    fig,
    "05_pima_ic_dis_test.png"
)


# ==========================================================
# 8. FIGURE 6 - CLEVELAND BASELINE
# ==========================================================

cleveland = df[
    df["Dataset"] == "UCI Cleveland"
]

fig, ax = plt.subplots(figsize=(9, 5))

x = np.arange(len(MODELS))
width = 0.18

for i, metric in enumerate(METRICS):

    stats = (
        cleveland.groupby("Model")[metric]
        .agg(["mean", "std"])
        .reindex(MODELS)
        * 100
    )

    ax.bar(
        x + (i - 1.5) * width,
        stats["mean"],
        width,
        yerr=stats["std"],
        capsize=3,
        color=COLORS[i],
        label=METRIC_LABELS[i]
    )

ax.set_xticks(x)
ax.set_xticklabels(MODEL_LABELS)

ax.set_ylabel("Ortalama performans (%)")

ax.set_xlabel("Sınıflandırma algoritması")

ax.set_title(
    "UCI Cleveland: Sızıntısız Referans "
    "Model Performansları"
)

ax.set_ylim(0, 110)

ax.legend(ncol=4, loc="lower center")

style_axis(ax)

save_figure(
    fig,
    "06_cleveland_referans.png"
)


# ==========================================================
# 9. COMPLETION
# ==========================================================

print("\n" + "=" * 65)
print("TÜM REVİZE GRAFİKLER OLUŞTURULDU")
print("=" * 65)

print(f"\nGrafik klasörü: {FIGURES_DIR}")
print(f"PNG dosya sayısı: {len(list(FIGURES_DIR.glob('*.png')))}")

print(
    "\nOrtalama Kaggle kayıt çakışma oranı: "
    f"%{leaky_rates.mean():.2f}"
)