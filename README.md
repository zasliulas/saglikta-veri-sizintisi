# Sağlık Veri Setlerinde Veri Sızıntısının Sınıflandırma Başarımına Etkisinin Deneysel Olarak İncelenmesi

*Experimental Analysis of the Impact of Data Leakage on Classification Performance in Health Datasets*

## Proje Bilgileri

- Üniversite: İstanbul Medeniyet Üniversitesi
- Bölüm: Bilgisayar Mühendisliği
- Ders: BIL497 – Bitirme Projesi I
- Öğrenci: Zeynep Aslı Ulaş
- Öğrenci Numarası: 23120205091
- Danışman: Dr. Öğr. Üyesi Tamer Uçar
- Akademik Dönem: 2026–2027 Güz

## Projenin Amacı

Bu proje, sağlık veri setleri üzerinde gerçekleştirilen makine öğrenmesi çalışmalarında veri sızıntısının sınıflandırma performansı ve model genellenebilirliği üzerindeki etkilerini deneysel olarak incelemektedir.

Kayıt tekrarından ve ön işleme adımlarından kaynaklanan veri sızıntısı mekanizmaları, sızıntılı ve sızıntısız deney protokolleri kullanılarak karşılaştırılmaktadır.

## Kullanılan Veri Setleri

| Veri Seti | Kayıt Sayısı | Öznitelik Sayısı | Mükerrer Kayıt |
|---|---:|---:|---:|
| UCI Cleveland Heart Disease | 303 | 13 | 0 |
| Kaggle Heart Disease | 1025 | 13 | 723 |
| Pima Indians Diabetes | 768 | 8 | 0 |

Kaggle veri setinde 302 benzersiz kayıt bulunmaktadır. Hedef kodlaması deneysel analizler doğrultusunda `1 - target` dönüşümüyle düzeltilmiştir.

Tüm veri setlerinde ortak hedef kodlaması kullanılmıştır:

- 0: Negatif sınıf
- 1: Pozitif sınıf

Ham veri dosyaları değiştirilmemiştir.

## Kullanılan Teknolojiler

- Python
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- Seaborn
- Git ve GitHub

## Sınıflandırma Algoritmaları

- Logistic Regression (LR)
- Random Forest (RF)
- Gradient Boosting (GB)

## Performans Metrikleri

- Accuracy
- ROC-AUC
- F1-Score
- Recall

## Deneysel Metodoloji

Deneyler 10 farklı rastgele başlangıç değeri kullanılarak gerçekleştirilmiştir.

Seed değerleri: 42, 10, 20, 30, 40, 50, 60, 70, 80 ve 90.

Kaggle ve Pima veri setlerinde sabit dış test kümeleri oluşturulmuştur. Dış test kümeleri model eğitimi ve ön işleme yöntemlerinin öğrenilmesi sırasında kullanılmamıştır.

Revize deneylerde toplam 240 model eğitimi ve 450 performans değerlendirmesi gerçekleştirilmiştir.

### Kaggle Heart Disease

Kayıt tekrarından kaynaklanan veri sızıntısı incelenmiştir. Aynı eğitilmiş modelin sızıntılı iç test ve kayıt çakışması bulunmayan sabit dış test performansları karşılaştırılmıştır.

### Pima Indians Diabetes

Ön işleme kaynaklı veri sızıntısı beş ayrı senaryo üzerinden incelenmiştir.

| Senaryo | Açıklama |
|---|---|
| S0 | Sızıntısız referans |
| S1 | KNN Imputation sızıntısı |
| S2 | StandardScaler sızıntısı |
| S3 | SelectKBest sızıntısı |
| S4 | Birleşik ön işleme sızıntısı |

## Temel Deneysel Bulgular

### Kaggle: İç ve Dış Test Doğruluk Karşılaştırması

| Model | Sızıntılı İç Test | Sabit Dış Test | Fark (Yüzde Puan) |
|---|---:|---:|---:|
| Logistic Regression | %84,39 | %83,11 | 1,28 |
| Random Forest | %99,45 | %82,46 | 16,99 |
| Gradient Boosting | %97,99 | %79,67 | 18,32 |

Sızıntılı iç test kümelerinde yüksek kayıt çakışma oranları gözlemlenmiştir. Sabit dış test kümelerinde eğitim verileriyle kayıt düzeyinde çakışma bulunmamaktadır.

### Pima: Öznitelik Seçimi Kontrolü

S0 ve S3 senaryolarında 10 farklı seed için aynı altı öznitelik seçilmiştir:

`preg`, `plas`, `skin`, `insu`, `mass`, `age`

Bu sonuç, iki senaryoda gözlemlenen özdeş sınıflandırma performanslarını açıklamaktadır.

Deneysel bulgular, veri sızıntısının her koşulda performans artışına neden olmadığını ve etkisinin kullanılan yöntem ile veri setine bağlı olduğunu göstermektedir.

## Proje Klasör Yapısı

```text
saglikta-veri-sizintisi/
├── data/
├── figures/
│   ├── eda/
│   └── revize/
├── results/
│   ├── eda/
│   └── revize/
├── src/
│   ├── veri_inceleme.py
│   ├── deneyler.py
│   ├── coklu_seed_deneyler.py
│   ├── grafik_olustur.py
│   ├── revize_deneyler.py
│   ├── revize_grafik_olustur.py
│   └── oznitelik_kontrolu.py
├── requirements.txt
└── README.md
```

## Kurulum

```bash
git clone https://github.com/zasliulas/saglikta-veri-sizintisi.git
cd saglikta-veri-sizintisi
python -m venv .venv
```

Windows ortamında sanal ortamın etkinleştirilmesi:

```powershell
.\.venv\Scripts\Activate.ps1
```

Gerekli kütüphanelerin kurulması:

```bash
pip install -r requirements.txt
```

## Güncel Deneylerin Çalıştırılması

```bash
python src/veri_inceleme.py
python src/revize_deneyler.py
python src/revize_grafik_olustur.py
python src/oznitelik_kontrolu.py
```

Deney sonuçları `results/revize/`, keşifçi veri analizi sonuçları `results/eda/` klasörüne kaydedilmektedir.

Grafikler `figures/revize/` ve `figures/eda/` klasörlerinde oluşturulmaktadır.

Önceki pilot deneylere ait kodlar ve sonuçlar araştırmanın gelişim sürecini belgelemek amacıyla korunmuştur. Güncel bilimsel değerlendirmelerde revize deney sonuçları esas alınmaktadır.

## Araştırmanın Sınırlılıkları

- Veri setlerinde hasta kimlikleri bulunmadığından hasta düzeyinde bağımsızlık doğrulanamamaktadır.
- Sabit dış test kümeleri aynı kaynak veri setlerinden oluşturulmuştur ve bağımsız klinik kohort niteliğinde değildir.
- Bulgular kullanılan veri setleri, algoritmalar ve deney protokolleri kapsamında değerlendirilmelidir.
- Kaggle veri setinin özgün kaynak sürümü kesin olarak doğrulanamamıştır.

## Veri Kaynakları

- UCI Heart Disease: https://archive.ics.uci.edu/dataset/45/heart+disease
- OpenML Pima Indians Diabetes: https://www.openml.org/d/37
- Kaggle Heart Disease: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset (olası kaynak; özgün sürüm eşleşmesi doğrulanmamıştır).

## Proje Durumu

2026–2027 güz döneminde veri inceleme, literatür araştırması, temel deneyler, çoklu seed deneyleri, revize deney protokolleri ve performans analizleri gerçekleştirilmiştir.

Bahar döneminde deneysel kapsamın genişletilmesi ve araştırma bulgularının ayrıntılı değerlendirilmesi planlanmaktadır.