# 🔮 Müşteri Kaybı Tahmini ve API Servisi

## Proje Açıklaması

Bu proje, Telco Customer Churn veri seti üzerinde müşteri kaybı (churn) tahmini yapan bir makine öğrenmesi sistemidir. Proje, veri ön işleme, birden fazla model eğitimi ve karşılaştırması, en iyi modelin seçimi ve bu modelin bir REST API servisi olarak sunulmasını kapsamaktadır.

## 📋 Özellikler

- **Veri Ön İşleme Pipeline'ı**: Otomatik veri temizleme, encoding ve ölçekleme
- **6 Farklı ML Modeli**: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, LightGBM
- **Hiperparametre Optimizasyonu**: GridSearchCV ile her model için en iyi parametreleri bulma
- **Model Karşılaştırma**: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Eğitim Süresi
- **REST API Servisi**: FastAPI ile çalışan `/predict` endpoint'i
- **Web Arayüzü**: Basit ve modern HTML arayüz
- **Docker Desteği**: Container ile kolay deployment

## 🗂 Proje Yapısı

```
churn_project/
├── data/                                 # Veri seti
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── src/                                  # Kaynak kodlar
│   ├── __init__.py
│   ├── data_preprocessing.py             # Veri ön işleme pipeline'ı
│   ├── model_training.py                 # Model eğitim ve değerlendirme
│   └── api.py                            # FastAPI web servisi
├── models/                               # Eğitilmiş modeller
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── encoding_info.pkl
│   ├── feature_columns.pkl
│   ├── model_metadata.json
│   └── model_comparison.csv
├── templates/                            # Web arayüzü
│   └── index.html
├── Dockerfile                            # Docker desteği
├── requirements.txt                      # Bağımlılıklar
└── README.md                             # Bu dosya
```

## 🚀 Kurulum ve Çalıştırma

### 1. Gereksinimler

```bash
pip install -r requirements.txt
```

### 2. Model Eğitimi

```bash
cd src
python model_training.py
```

Bu komut:
- Veri setini yükler ve ön işlemden geçirir
- 6 farklı modeli hiperparametre optimizasyonu ile eğitir
- Modelleri karşılaştırır ve en iyisini seçer
- En iyi modeli `models/` klasörüne kaydeder

### 3. API Servisini Başlatma

```bash
cd src
uvicorn api:app --host 0.0.0.0 --port 8000
```

veya:

```bash
cd src
python api.py
```

### 4. API'yi ve Web Arayüzünü Test Etme

API başarıyla başlatıldıktan sonra (siyah ekranı kapatmayın), test etmek için tarayıcınızdan aşağıdaki adreslere gidebilirsiniz:

- 🌐 **Web Arayüzü (Kullanıcı Ekranı)**: http://localhost:8000
  > ⚠️ **ÖNEMLİ NOT:** `templates/index.html` dosyasına çift tıklayarak **AÇMAYIN**, aksi takdirde tahmin işlemi sırasında "Failed to fetch" hatası alırsınız. Sistemin çalışması için mutlaka tarayıcıya `http://localhost:8000` yazarak girmelisiniz.

- ⚙️ **Swagger UI (Geliştirici Ekranı)**: http://localhost:8000/docs
- 💚 **Sağlık Kontrolü**: http://localhost:8000/health

#### Curl ile Test:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85
  }'
```

#### Beklenen Yanıt:

```json
{
  "prediction": "Yes",
  "probability": 0.72,
  "model_used": "XGBoost"
}
```

## 🐳 Docker ile Çalıştırma

### Build:
```bash
docker build -t churn-prediction-api .
```

### Çalıştırma:
```bash
docker run -p 8000:8000 churn-prediction-api
```

## 📊 Veri Seti

**Kaynak**: [Kaggle - Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

| Bilgi | Değer |
|-------|-------|
| Toplam Kayıt | 7,043 |
| Özellik Sayısı | 20 |
| Hedef Değişken | Churn (Yes/No) |
| Churn Oranı | %26.5 |

### Özellikler:

| Özellik | Açıklama | Tip |
|---------|----------|-----|
| gender | Cinsiyet | Kategorik |
| SeniorCitizen | Yaşlı müşteri (0/1) | Sayısal |
| Partner | Partner durumu | Kategorik |
| Dependents | Bağımlı durumu | Kategorik |
| tenure | Hizmet süresi (ay) | Sayısal |
| PhoneService | Telefon hizmeti | Kategorik |
| MultipleLines | Çoklu hat | Kategorik |
| InternetService | İnternet servisi | Kategorik |
| OnlineSecurity | Online güvenlik | Kategorik |
| OnlineBackup | Online yedekleme | Kategorik |
| DeviceProtection | Cihaz koruma | Kategorik |
| TechSupport | Teknik destek | Kategorik |
| StreamingTV | TV yayını | Kategorik |
| StreamingMovies | Film yayını | Kategorik |
| Contract | Sözleşme tipi | Kategorik |
| PaperlessBilling | Kağıtsız fatura | Kategorik |
| PaymentMethod | Ödeme yöntemi | Kategorik |
| MonthlyCharges | Aylık ücret | Sayısal |
| TotalCharges | Toplam ücret | Sayısal |

## 🛠 Teknoloji Stack

- **Python 3.10+**
- **pandas, numpy** - Veri işleme
- **scikit-learn** - ML modelleri ve ön işleme
- **xgboost** - XGBoost modeli
- **lightgbm** - LightGBM modeli
- **FastAPI** - REST API servisi
- **uvicorn** - ASGI server
- **joblib** - Model serileştirme
- **Docker** - Konteynerleştirme

## 📈 Model Performansı

Model eğitimi sonrası karşılaştırma tablosu `models/model_comparison.csv` dosyasında bulunabilir.

Değerlendirme metrikleri:
- **Accuracy**: Genel doğruluk
- **Precision**: Pozitif tahminlerin doğruluğu
- **Recall**: Gerçek pozitiflerin yakalanma oranı
- **F1-Score**: Precision ve Recall'un harmonik ortalaması
- **ROC-AUC**: ROC eğrisi altında kalan alan
- **Eğitim Süresi**: Model eğitim süresi (saniye)
