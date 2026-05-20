# XAI Meta-Learning Flask Uygulaması — Nasıl Çalışır?

## Büyük Resim

```mermaid
graph LR
    A["🧑‍💻 Kullanıcı<br/>(Tarayıcı)"] -->|HTTP İsteği| B["🌐 Flask Backend<br/>(app.py)"]
    B -->|Model Yükle| C["📦 meta_model.pkl<br/>(LightGBM)"]
    B -->|Imputer Yükle| D["📦 data_imputer.pkl<br/>(SimpleImputer)"]
    B -->|SHAP Hesapla| E["🧠 SHAP<br/>TreeExplainer"]
    B -->|JSON Yanıt| A
    C --> E
```

Uygulama klasik bir **istemci-sunucu** mimarisinde çalışır. Tarayıcı (frontend) kullanıcıdan veri alır, Flask sunucusuna (backend) gönderir. Sunucu, önceden eğitilmiş LightGBM modelini ve SHAP'ı kullanarak tahmin + açıklama üretir ve JSON olarak geri döner.

---

## 1. Sunucu Başlatılırken Ne Olur?

[app.py](file:///Users/chu/Projects/xai-meta-learning-flask/app.py) çalıştırıldığında, **sunucu ayağa kalkmadan önce** 3 kritik bileşen belleğe yüklenir:

```mermaid
sequenceDiagram
    participant S as Sunucu Başlatma
    participant M as Model Dosyaları
    participant R as RAM

    S->>M: meta_model.pkl oku
    M-->>R: LightGBM model belleğe alındı
    S->>M: data_imputer.pkl oku
    M-->>R: Imputer belleğe alındı
    S->>M: X_test_sample.csv oku
    M-->>R: 14,000 test örneği belleğe alındı
    S->>R: SHAP TreeExplainer oluştur
    Note over R: ✅ Uygulama hazır!
```

İlgili kod: [app.py — Başlangıç yüklemeleri](file:///Users/chu/Projects/xai-meta-learning-flask/app.py#L24-L37)

```python
model = joblib.load(MODEL_PATH)          # Eğitilmiş LightGBM
imputer = joblib.load(IMPUTER_PATH)      # Eksik veri doldurucu
X_test = pd.read_csv(TEST_DATA_PATH)     # 14,000 test örneği
explainer = shap.TreeExplainer(model)    # SHAP açıklayıcı
```

> [!IMPORTANT]
> Bu bileşenler **bir kez** yüklenir ve tüm isteklerde yeniden kullanılır. Her istekte dosyadan okuma yapılmaz — bu sayede yanıt süresi çok hızlıdır.

---

## 2. Üç Sekme, Üç İş Akışı

### Sekme 1: Dashboard — Genel Bakış

```mermaid
sequenceDiagram
    participant B as Tarayıcı
    participant F as Flask /api/dashboard
    participant SH as SHAP

    B->>F: GET /api/dashboard
    F->>F: lcbench_features_clean.csv oku (70K satır)
    F->>F: Başarılı/Başarısız sayıları hesapla
    F->>SH: 200 test örneği üzerinde SHAP hesapla
    SH-->>F: Ortalama |SHAP| değerleri
    F->>F: Summary plot PNG üret (matplotlib)
    F-->>B: JSON {stats, global_importance, summary_plot_base64}
    B->>B: İstatistik kartları, tablo ve grafiği render et
```

**Ne gösterir:**
- 70,000 konfigürasyonun başarı/başarısızlık dağılımı
- Global özellik önem sıralaması (hangi özellik modeli en çok etkiliyor?)
- Model bilgileri (algoritma, ROC-AUC, epoch eşiği vb.)

İlgili kod: [app.py — dashboard_data()](file:///Users/chu/Projects/xai-meta-learning-flask/app.py#L133-L180)

---

### Sekme 2: Tahmin — Manuel Konfigürasyon Testi

Bu sekme uygulamanın **ana kullanım senaryosudur**. Akış:

```mermaid
sequenceDiagram
    participant K as Kullanıcı
    participant B as Tarayıcı (JS)
    participant F as Flask /api/predict
    participant M as LightGBM Model
    participant SH as SHAP

    K->>B: 128 özellik değerini girer (veya örnek yükler)
    B->>F: POST /api/predict {features: [128 değer]}
    F->>F: DataFrame oluştur (128 sütun)
    F->>F: Imputer ile NaN temizle
    F->>M: model.predict() → 0 veya 1
    F->>M: model.predict_proba() → %olasılık
    F->>SH: explainer.shap_values() → 128 SHAP değeri
    SH-->>F: Her özelliğin tahmine etkisi
    F->>F: SHAP bar grafiği üret (PNG → base64)
    F-->>B: JSON {prediction, probability, top_features, shap_plot}
    B->>B: Sonuç kartı + grafik + tablo render et
    B-->>K: "BAŞARILI ✅ %94.3" veya "BAŞARISIZ ❌ %2.1"
```

**128 özellik 3 gruba ayrılır:**

| Grup | Özellik Sayısı | Örnek |
|------|---------------|-------|
| **Hiperparametreler** | 8 | `learning_rate`, `batch_size`, `momentum` |
| **İlk 10 Epoch Metrikleri** | 10 | `val_acc_mean`, `train_loss_momentum` |
| **Veri Seti Meta Özellikleri** | 110 | `NumberOfClasses`, `MeanKurtosis...` |

İlgili kod: [app.py — predict()](file:///Users/chu/Projects/xai-meta-learning-flask/app.py#L82-L131)

> [!TIP]
> "Örnek Veri Yükle" butonu, test setindeki ilk konfigürasyonun değerlerini otomatik olarak forma doldurur. Hızlı test için idealdir.

---

### Sekme 3: Test Verileri Gezgini

```mermaid
sequenceDiagram
    participant K as Kullanıcı
    participant B as Tarayıcı
    participant F1 as Flask /api/test_samples
    participant F2 as Flask /api/predict_sample

    B->>F1: GET /api/test_samples
    F1-->>B: 50 konfigürasyon listesi (BS, LR, Acc)
    K->>B: Listedeki #7 konfigürasyona tıklar
    B->>F2: POST /api/predict_sample {index: 7}
    F2->>F2: X_test[7] → tahmin + SHAP hesapla
    F2-->>B: Sonuç + SHAP grafiği
    B-->>K: Anlık analiz sonucu
```

Bu sekme, **test setindeki gerçek konfigürasyonları** tek tıkla analiz etmeye yarar. Form doldurmaya gerek yoktur.

İlgili kod: [app.py — predict_sample()](file:///Users/chu/Projects/xai-meta-learning-flask/app.py#L134-L174)

---

## 3. SHAP Kök Neden Analizi Nasıl Çalışır?

SHAP, modelin bir tahmini **neden** yaptığını açıklar. Her özelliğe bir "katkı puanı" verir:

```
Tahmin = Beklenen Değer + SHAP(özellik_1) + SHAP(özellik_2) + ... + SHAP(özellik_128)
```

```mermaid
graph LR
    subgraph "Örnek Analiz"
        E["Beklenen Değer<br/>-1.02"] --> P["Nihai Tahmin<br/>BAŞARISIZ"]
        V1["val_acc_max = 42.3<br/>SHAP: -2.69 🔴"] --> P
        V2["EquivalentNumberOfAtts = 3250<br/>SHAP: -1.31 🔴"] --> P
        V3["train_loss_min = 0.88<br/>SHAP: +0.22 🟢"] --> P
    end

    style V1 fill:#2d1a1a,stroke:#ef4444,color:#fca5a5
    style V2 fill:#2d1a1a,stroke:#ef4444,color:#fca5a5
    style V3 fill:#1a2d1a,stroke:#10b981,color:#6ee7b7
```

- 🟢 **Pozitif SHAP** → Bu özellik "BAŞARILI" tahminine katkı yapıyor
- 🔴 **Negatif SHAP** → Bu özellik "BAŞARISIZ" tahminine katkı yapıyor

İlgili kod: [app.py — generate_shap_force_plot()](file:///Users/chu/Projects/xai-meta-learning-flask/app.py#L208-L255)

---

## 4. Dosya Mimarisi

```
xai-meta-learning-flask/
├── app.py                          ← 🌐 Flask sunucu (ana uygulama)
├── templates/
│   └── index.html                  ← 📄 3 sekmeli HTML arayüz
├── static/
│   ├── css/style.css               ← 🎨 Dark theme CSS
│   └── js/app.js                   ← ⚡ Frontend JavaScript
├── models/
│   ├── meta_model.pkl              ← 🤖 Eğitilmiş LightGBM model
│   └── data_imputer.pkl            ← 🔧 Eksik veri doldurucu
├── data/processed/
│   ├── lcbench_features_clean.csv  ← 📊 70K temizlenmiş veri (dashboard)
│   └── X_test_sample.csv           ← 📊 14K test verisi (explorer)
├── src/                            ← 🏗️ Orijinal ML pipeline modülleri
│   ├── data_engineering.py
│   ├── data_preprocessing.py
│   ├── model_training.py
│   └── xai_explainer.py
└── venv/                           ← 📦 Python sanal ortamı
```

---

## 5. Veri Akış Özeti

```mermaid
flowchart TD
    A["Ham Veri<br/>data_2k.json (3.2 GB)"] -->|data_engineering.py| B["Özellik Seti<br/>lcbench_features.csv"]
    B -->|data_preprocessing.py| C["Temiz Veri<br/>lcbench_features_clean.csv"]
    C -->|model_training.py| D["Eğitilmiş Model<br/>meta_model.pkl"]
    C -->|model_training.py| E["Test Verisi<br/>X_test_sample.csv"]
    D --> F["🌐 Flask app.py"]
    E --> F
    F -->|Her istek| G["Tahmin + SHAP Analizi"]
    G --> H["📱 Tarayıcı UI"]
```

> [!NOTE]
> `src/` altındaki modüller (data_engineering, model_training vb.) **offline pipeline**'dır — model eğitimi sırasında bir kez çalıştırılmıştır. Flask uygulaması sadece **eğitilmiş modeli** ve **test verisini** kullanır.
