# 🧠 XAI Meta-Learning — Açıklanabilir Yapay Zeka ile Eğitim Başarı Tahmini

<div align="center">

**Derin öğrenme modelinin eğitim başarısını, daha eğitim bitmeden tahmin edin.**
**SHAP tabanlı kök neden analizi ile modelin *neden* öyle karar verdiğini anlayın.**

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-2.x-000000?style=for-the-badge&logo=flask&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Classifier-02569B?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-FF6F00?style=for-the-badge)

</div>

---

## 📌 Proje Özeti

Bu proje, **LCBench** veri seti üzerinde meta-öğrenme (meta-learning) yaklaşımını kullanarak, bir derin öğrenme modelinin eğitiminin **ilk 10 epoch'una** bakarak **50. epoch sonundaki başarı durumunu** tahmin eder.

### Ne Yapar?

1. **Erken Tahmin**: İlk 10 epoch'taki loss/accuracy trendlerini ve hiperparametre konfigürasyonunu analiz ederek, eğitimin tamamlanmasını beklemeden başarılı olup olmayacağını tahmin eder.
2. **Açıklanabilir Karar**: SHAP (SHapley Additive exPlanations) ile her bir özelliğin tahmine olan katkısını görselleştirir — "neden başarısız?" sorusuna somut cevap verir.
3. **İnteraktif Web Arayüzü**: Flask tabanlı dashboard ile modelle etkileşim kurabilir, hazır senaryoları test edebilir, kendi konfigürasyonunuzu girebilirsiniz.

---

## 🏗️ Proje Mimarisi

```
xai-meta-learning-flask/
│
├── app.py                          # 🌐 Flask web sunucusu (ana uygulama)
├── main.py                         # 🚀 Pipeline giriş noktası
├── requirements.txt                # 📦 Python bağımlılıkları
├── README.md                       # 📄 Bu dosya
│
├── src/                            # 🏭 ML Pipeline Modülleri
│   ├── lcbench_api.py              #    LCBench API sarmalayıcısı
│   ├── data_engineering.py         #    Ham veriden özellik çıkarımı
│   ├── data_preprocessing.py       #    Veri temizleme ve ön işleme
│   ├── model_training.py           #    Model eğitimi (LightGBM vs RandomForest)
│   └── xai_explainer.py            #    SHAP analizi ve görselleştirme
│
├── models/                         # 🤖 Eğitilmiş Model Dosyaları
│   ├── meta_model.pkl              #    LightGBM sınıflandırıcı (~352 KB)
│   └── data_imputer.pkl            #    SimpleImputer (~5 KB)
│
├── data/
│   ├── raw/                        # 📥 Ham Veriler
│   │   ├── data_2k.json            #    LCBench ham veri seti (3.1 GB) ⚠️ Git dışında
│   │   └── metafeatures.json       #    Veri seti meta özellikleri
│   └── processed/                  # 📊 İşlenmiş Veriler
│       ├── lcbench_features.csv    #    Çıkarılmış özellik seti (95 MB) ⚠️ Git dışında
│       ├── lcbench_features_clean.csv  # Temizlenmiş veri (86 MB) ⚠️ Git dışında
│       └── X_test_sample.csv       #    Test verisi (~27 MB, 14K örnek)
│
├── templates/
│   └── index.html                  # 📄 Ana sayfa HTML şablonu
├── static/
│   ├── css/style.css               # 🎨 Dark theme CSS
│   └── js/app.js                   # ⚡ Frontend JavaScript
│
├── notebooks/                      # 📓 Jupyter Notebooks
│   ├── data_analysis.ipynb         #    Keşifsel veri analizi (EDA)
│   └── feature_analysis.ipynb      #    Özellik analizi
│
└── reports/figures/                # 📈 Üretilmiş Görseller
    ├── shap_summary_plot.png       #    Global SHAP özet grafiği
    └── shap_force_plot.html        #    Tekil SHAP force plot (interaktif)
```

---

## ⚙️ Kurulum

### Gereksinimler

- **Python 3.8+**
- **pip** (Python paket yöneticisi)

### 1. Repoyu Klonlayın

```bash
git clone https://github.com/KULLANICI_ADIN/xai-meta-learning-flask.git
cd xai-meta-learning-flask
```

### 2. Sanal Ortam Oluşturun ve Aktifleştirin

```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows
```

### 3. Bağımlılıkları Yükleyin

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Büyük Veri Dosyalarını Edinin

GitHub'ın 100 MB dosya limiti nedeniyle bazı büyük veri dosyaları repo'ya dahil edilmemiştir. Uygulamanın **Dashboard** sekmesinin tam çalışabilmesi için bu dosyaların temin edilmesi gerekir:

| Dosya | Boyut | Gereklilik | Nasıl Elde Edilir? |
|---|---|---|---|
| `data/raw/data_2k.json` | 3.1 GB | Pipeline'ı sıfırdan çalıştırmak için | [LCBench veri setinden](https://github.com/automl/LCBench) indirin |
| `data/processed/lcbench_features.csv` | 95 MB | Opsiyonel (ara çıktı) | `python src/data_engineering.py` |
| `data/processed/lcbench_features_clean.csv` | 86 MB | Dashboard sekmesi için | `python src/data_preprocessing.py` |

> **Not:** `Tahmin` ve `Test Verileri` sekmeleri büyük dosyalar olmadan da çalışır. Yalnızca repo'daki `X_test_sample.csv` (27 MB) ve model dosyaları yeterlidir.

---

## 🚀 Uygulamayı Çalıştırma

```bash
python app.py
```

Başarılı çalıştığında terminalde şu çıktıyı göreceksiniz:

```
📦 Model ve bileşenler yükleniyor...
🧠 SHAP TreeExplainer hazırlanıyor...
✅ Uygulama hazır!
 * Serving Flask app 'app'
 * Debug mode: on
 * Running on http://127.0.0.1:5000
```

Tarayıcıda **[http://127.0.0.1:5000](http://127.0.0.1:5000)** adresine giderek uygulamayı açabilirsiniz.

---

## 🖥️ Uygulama Sekmeleri

### 1. 📊 Dashboard — Genel Bakış

- 70,000+ konfigürasyonun başarı/başarısızlık dağılımı
- SHAP tabanlı global özellik önem sıralaması
- Model performans metrikleri

### 2. 🎯 Tahmin — Konfigürasyon Testi

- **Hazır Senaryolar**: Optimal, sınırda ve başarısız konfigürasyonları tek tıkla test edin
- **Manuel Giriş**: 8 hiperparametre + 10 zaman serisi özelliği girerek kendi konfigürasyonunuzu analiz edin
- **SHAP Kök Neden Analizi**: Her özelliğin tahmine olan katkısını görselleştirin

### 3. 🔬 Test Verileri Gezgini

- Test setindeki 14,000 gerçek konfigürasyonu liste halinde görüntüleyin
- Herhangi bir konfigürasyona tıklayarak anlık tahmin + SHAP analizi alın

---

## 🔌 API Endpoint'leri

| Endpoint | Metot | Açıklama |
|---|---|---|
| `/` | GET | Ana sayfa (HTML arayüz) |
| `/api/dashboard` | GET | Dashboard istatistikleri ve global SHAP |
| `/api/features` | GET | Özellik isimleri ve örnek değerler |
| `/api/scenarios` | GET | Hazır senaryo listesi |
| `/api/predict` | POST | Manuel konfigürasyon tahmini |
| `/api/predict_sample` | POST | Test setinden indeks ile tahmin |
| `/api/predict_batch` | POST | Toplu senaryo karşılaştırması |
| `/api/test_samples` | GET | Test örnek listesi (ilk 50) |

### Örnek API Kullanımı

```bash
# Bir test örneğini tahmin et
curl -X POST http://127.0.0.1:5000/api/predict_sample \
  -H "Content-Type: application/json" \
  -d '{"index": 42}'
```

---

## 🔄 ML Pipeline (Sıfırdan Çalıştırma)

Eğer modeli sıfırdan eğitmek veya veri setini yeniden işlemek isterseniz, pipeline'ı sırasıyla çalıştırın:

```bash
# 1. Ham veriden özellik çıkarımı (data_2k.json gerekli — 3.1 GB)
python src/data_engineering.py

# 2. Veri temizleme ve ön işleme
python src/data_preprocessing.py

# 3. Model eğitimi (LightGBM vs RandomForest yarıştırması)
python src/model_training.py

# 4. SHAP analizi ve rapor üretimi
python src/xai_explainer.py
```

> **Önemli:** 1. adım için `data/raw/data_2k.json` (3.1 GB) dosyasının mevcut olması gerekir. Bu dosya [LCBench](https://github.com/automl/LCBench) projesinden indirilebilir.

---

## 🧪 Teknik Detaylar

| Bileşen | Detay |
|---|---|
| **Meta-Learner** | LightGBM Classifier (n_estimators=100, max_depth=7) |
| **Sınıf Dengeleme** | SMOTE (Synthetic Minority Oversampling) |
| **Eksik Veri** | SimpleImputer (median stratejisi) |
| **Açıklanabilirlik** | SHAP TreeExplainer |
| **Başarı Eşiği** | 50. epoch'ta val_accuracy ≥ %80 |
| **Özellik Sayısı** | 128 (8 HP + 10 zaman serisi + 110 meta-özellik) |
| **Veri Seti** | LCBench — ~70,000 konfigürasyon, 35 veri seti |
| **Backend** | Flask (Python) |
| **Frontend** | Vanilla HTML/CSS/JS (Dark theme) |

---

## 📝 Lisans

Bu proje akademik / eğitim amaçlıdır.

---

## 🙏 Teşekkürler

- [LCBench](https://github.com/automl/LCBench) — Veri seti
- [SHAP](https://github.com/shap/shap) — Açıklanabilir yapay zeka kütüphanesi
- [LightGBM](https://github.com/microsoft/LightGBM) — Gradient boosting framework
