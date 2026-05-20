# XAI Meta-Learning Flask Uygulaması ✅

## Uygulama Çalışıyor

**URL:** `http://127.0.0.1:5000`

## Oluşturulan Dosyalar

| Dosya | Açıklama |
|-------|----------|
| `app.py` | Flask backend — model yükleme, tahmin, SHAP analizi API'leri |
| `templates/index.html` | Premium dark-theme arayüz (3 sekmeli) |
| `static/css/style.css` | Modern CSS — glassmorphism, gradients, animasyonlar |
| `static/js/app.js` | Frontend logic — API çağrıları, form yönetimi, grafikler |

## 3 Ana Sekme

### 1. Dashboard
- Toplam konfigürasyon sayısı: **70,000**
- Başarılı/Başarısız dağılımı ve başarı oranı
- Global SHAP özellik önem sıralaması (Top 20 görsel + tablo)
- Model bilgileri paneli (algoritma, ROC-AUC, özellik sayısı vb.)

### 2. Tahmin (Predict)
- **128 özellik** için form girdisi (3 bölüm: Hiperparametre, İlk 10 Epoch, Meta Özellikler)
- "Örnek Veri Yükle" butonu ile hızlı test
- Tahmin sonucu: BAŞARILI/BAŞARISIZ + olasılık barı
- **SHAP Kök Neden Analizi** grafiği — en etkili 15 özellik

### 3. Test Verileri (Explorer)
- Test setinden 50 konfigürasyon listesi
- Tek tıkla anlık tahmin + SHAP analizi

## API Endpoints

| Endpoint | Method | Açıklama |
|----------|--------|----------|
| `/api/dashboard` | GET | Model performansı, global SHAP |
| `/api/features` | GET | Form için özellik bilgileri |
| `/api/predict` | POST | Manuel değerlerle tahmin |
| `/api/predict_sample` | POST | Test setinden index ile tahmin |
| `/api/test_samples` | GET | Test set konfigürasyon listesi |

## Test Sonuçları

```
Dashboard API  → ✅ 200 OK (70,000 config, 128 feature)
Predict Sample → ✅ 200 OK (SHAP plot + top features)
```

## Başlatma

```bash
cd /Users/chu/Projects/xai-meta-learning-flask
source venv/bin/activate
python app.py
```

> [!NOTE]
> Uygulama şu anda `http://127.0.0.1:5000` adresinde çalışmaktadır.
