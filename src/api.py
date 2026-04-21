"""
Müşteri Kaybı Tahmini API Servisi
==================================
FastAPI kullanarak REST API servisi.

Endpoints:
- GET  /           : API durumu ve bilgileri
- GET  /health     : Sağlık kontrolü
- POST /predict    : Müşteri bilgileriyle churn tahmini
- GET  /model-info : Model bilgileri
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Optional

# Proje kök dizini
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# FastAPI uygulaması
app = FastAPI(
    title="Müşteri Kaybı Tahmini API",
    description="Telco müşteri kaybı (churn) tahmini yapan REST API servisi.",
    version="1.0.0"
)


# ============================================================
# Model ve Bileşenleri Yükleme
# ============================================================
def load_model_components():
    """Model, scaler ve encoding bilgilerini yükler."""
    model_path = os.path.join(MODELS_DIR, 'best_model.pkl')
    scaler_path = os.path.join(MODELS_DIR, 'scaler.pkl')
    encoding_path = os.path.join(MODELS_DIR, 'encoding_info.pkl')
    features_path = os.path.join(MODELS_DIR, 'feature_columns.pkl')
    metadata_path = os.path.join(MODELS_DIR, 'model_metadata.json')

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model dosyası bulunamadı: {model_path}. "
            "Önce model eğitimini çalıştırın."
        )

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    encoding_info = joblib.load(encoding_path)
    feature_columns = joblib.load(features_path)

    metadata = {}
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

    return {
        'model': model,
        'scaler': scaler,
        'encoding_info': encoding_info,
        'feature_columns': feature_columns,
        'metadata': metadata
    }


# Global olarak model bileşenlerini yükle
try:
    components = load_model_components()
    MODEL_LOADED = True
except Exception as e:
    components = None
    MODEL_LOADED = False
    print(f"UYARI: Model yüklenemedi: {e}")


# ============================================================
# Pydantic Modelleri (Request/Response)
# ============================================================
class CustomerInput(BaseModel):
    """Müşteri bilgileri input modeli."""
    gender: str = Field(..., description="Cinsiyet: Male/Female",
                        examples=["Female"])
    SeniorCitizen: int = Field(..., description="Yaşlı müşteri: 0/1",
                               examples=[0])
    Partner: str = Field(..., description="Partner: Yes/No",
                         examples=["Yes"])
    Dependents: str = Field(..., description="Bağımlı: Yes/No",
                            examples=["No"])
    tenure: int = Field(..., description="Hizmet süresi (ay)",
                        examples=[12])
    PhoneService: str = Field(..., description="Telefon hizmeti: Yes/No",
                              examples=["Yes"])
    MultipleLines: str = Field(...,
                               description="Çoklu hat: Yes/No/No phone service",
                               examples=["No"])
    InternetService: str = Field(...,
                                 description="İnternet servisi: DSL/Fiber optic/No",
                                 examples=["DSL"])
    OnlineSecurity: str = Field(...,
                                description="Online güvenlik: Yes/No/No internet service",
                                examples=["Yes"])
    OnlineBackup: str = Field(...,
                              description="Online yedekleme: Yes/No/No internet service",
                              examples=["No"])
    DeviceProtection: str = Field(...,
                                  description="Cihaz koruma: Yes/No/No internet service",
                                  examples=["No"])
    TechSupport: str = Field(...,
                             description="Teknik destek: Yes/No/No internet service",
                             examples=["No"])
    StreamingTV: str = Field(...,
                             description="TV yayını: Yes/No/No internet service",
                             examples=["No"])
    StreamingMovies: str = Field(...,
                                 description="Film yayını: Yes/No/No internet service",
                                 examples=["No"])
    Contract: str = Field(...,
                          description="Sözleşme: Month-to-month/One year/Two year",
                          examples=["Month-to-month"])
    PaperlessBilling: str = Field(...,
                                  description="Kağıtsız fatura: Yes/No",
                                  examples=["Yes"])
    PaymentMethod: str = Field(
        ...,
        description="Ödeme yöntemi: Electronic check/Mailed check/"
                    "Bank transfer (automatic)/Credit card (automatic)",
        examples=["Electronic check"]
    )
    MonthlyCharges: float = Field(..., description="Aylık ücret",
                                  examples=[29.85])
    TotalCharges: float = Field(..., description="Toplam ücret",
                                examples=[29.85])


class PredictionResponse(BaseModel):
    """Tahmin sonucu response modeli."""
    prediction: str = Field(..., description="Tahmin: Yes (ayrılacak) / No (kalacak)")
    probability: float = Field(..., description="Ayrılma olasılığı (0-1)")
    model_used: str = Field(..., description="Kullanılan model adı")


class HealthResponse(BaseModel):
    """Sağlık kontrolü response modeli."""
    status: str
    model_loaded: bool
    model_name: Optional[str] = None


class ModelInfoResponse(BaseModel):
    """Model bilgileri response modeli."""
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: Optional[float] = None
    feature_columns: list


# ============================================================
# Yardımcı Fonksiyonlar
# ============================================================
def preprocess_input(input_data: dict) -> pd.DataFrame:
    """
    API'den gelen müşteri verisini model için hazırlar.
    """
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model yüklenmemiş.")

    encoding_info = components['encoding_info']
    scaler = components['scaler']
    feature_columns = components['feature_columns']

    df = pd.DataFrame([input_data])

    # Binary sütunları Label Encode et
    for col, le in encoding_info['label_encoders'].items():
        if col in df.columns:
            try:
                df[col] = le.transform(df[col])
            except ValueError as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"Geçersiz değer '{df[col].values[0]}' sütun '{col}' için. "
                           f"Geçerli değerler: {list(le.classes_)}"
                )

    # Çoklu kategorik sütunları One-Hot Encode et
    multi_cols = encoding_info.get('multi_cols', [])
    multi_cols_in_df = [c for c in multi_cols if c in df.columns]
    if multi_cols_in_df:
        df = pd.get_dummies(df, columns=multi_cols_in_df, drop_first=True, dtype=int)

    # Eksik sütunları 0 ile doldur
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0

    # Sütun sırasını düzelt
    df = df[feature_columns]

    # Sayısal sütunları ölçekle
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    cols_to_scale = [c for c in numerical_cols if c in df.columns]
    if cols_to_scale:
        df[cols_to_scale] = scaler.transform(df[cols_to_scale])

    return df


# ============================================================
# API Endpoints
# ============================================================
@app.get("/", response_class=HTMLResponse)
async def root():
    """Ana sayfa - API bilgileri ve basit arayüz."""
    html_path = os.path.join(BASE_DIR, 'templates', 'index.html')
    if os.path.exists(html_path):
        with open(html_path, 'r', encoding='utf-8') as f:
            return f.read()

    return HTMLResponse(content="""
    <html>
    <head><title>Müşteri Kaybı Tahmini API</title></head>
    <body>
        <h1>Müşteri Kaybı Tahmini API</h1>
        <p>Telco müşteri kaybı (churn) tahmini yapan REST API servisi.</p>
        <ul>
            <li><a href="/docs">API Dokümantasyonu (Swagger UI)</a></li>
            <li><a href="/health">Sağlık Kontrolü</a></li>
            <li><a href="/model-info">Model Bilgileri</a></li>
        </ul>
    </body>
    </html>
    """)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """API sağlık kontrolü."""
    model_name = None
    if MODEL_LOADED and components:
        model_name = components.get('metadata', {}).get('model_name', 'Bilinmiyor')

    return HealthResponse(
        status="healthy" if MODEL_LOADED else "unhealthy",
        model_loaded=MODEL_LOADED,
        model_name=model_name
    )


@app.get("/model-info", response_model=ModelInfoResponse)
async def model_info():
    """Eğitilmiş model hakkında bilgi döndürür."""
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model yüklenmemiş.")

    metadata = components.get('metadata', {})
    return ModelInfoResponse(
        model_name=metadata.get('model_name', 'Bilinmiyor'),
        accuracy=metadata.get('accuracy', 0),
        precision=metadata.get('precision', 0),
        recall=metadata.get('recall', 0),
        f1_score=metadata.get('f1_score', 0),
        roc_auc=metadata.get('roc_auc'),
        feature_columns=metadata.get('feature_columns', [])
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(customer: CustomerInput):
    """
    Müşteri bilgilerini alıp churn tahmini yapar.

    Müşteri bilgilerini JSON formatında gönderin.
    Model, müşterinin hizmeti bırakıp bırakmayacağını tahmin eder.
    """
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model yüklenmemiş.")

    try:
        # Input verisini hazırla
        input_dict = customer.model_dump()
        processed_data = preprocess_input(input_dict)

        # Tahmin
        model = components['model']
        prediction = model.predict(processed_data)[0]

        # Olasılık
        try:
            probability = model.predict_proba(processed_data)[0][1]
        except Exception:
            probability = float(prediction)

        # Sonuç
        model_name = components.get('metadata', {}).get('model_name', 'Bilinmiyor')

        return PredictionResponse(
            prediction="Yes" if prediction == 1 else "No",
            probability=round(float(probability), 4),
            model_used=model_name
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tahmin hatası: {str(e)}")


# ============================================================
# Uygulama Başlatma
# ============================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
