"""
Veri Ön İşleme Modülü
=====================
Telco Customer Churn veri seti için veri temizleme, dönüştürme ve
hazırlama pipeline'ı.

Bu modül:
- Veri yükleme ve temizleme
- Kategorik değişkenleri encode etme
- Sayısal değişkenleri ölçekleme
- Train/Test bölme
- Dengesiz veri için SMOTE uygulama
işlemlerini gerçekleştirir.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os


def load_data(filepath: str) -> pd.DataFrame:
    """
    CSV dosyasından veri setini yükler.

    Args:
        filepath: CSV dosyasının yolu

    Returns:
        pd.DataFrame: Yüklenen veri seti
    """
    df = pd.read_csv(filepath)
    print(f"Veri seti yüklendi: {df.shape[0]} satır, {df.shape[1]} sütun")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Veri temizleme işlemleri:
    - customerID sütununu kaldırma
    - TotalCharges'daki boş stringleri düzeltme
    - Churn sütununu binary'ye çevirme

    Args:
        df: Ham veri seti

    Returns:
        pd.DataFrame: Temizlenmiş veri seti
    """
    df = df.copy()

    # customerID sütununu kaldır
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)
        print("customerID sütunu kaldırıldı.")

    # TotalCharges'daki boş stringleri 0'a çevir ve float'a dönüştür
    df['TotalCharges'] = df['TotalCharges'].replace(' ', '0')
    df['TotalCharges'] = df['TotalCharges'].astype(float)
    print(f"TotalCharges düzeltildi. Tip: {df['TotalCharges'].dtype}")

    # Churn sütununu binary'ye çevir (Yes=1, No=0)
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    print("Churn sütunu binary'ye dönüştürüldü.")

    # Eksik veri kontrolü
    missing = df.isnull().sum().sum()
    print(f"Toplam eksik değer: {missing}")

    return df


def encode_features(df: pd.DataFrame) -> tuple:
    """
    Kategorik değişkenleri encode eder.
    - Binary kategorik değişkenler için Label Encoding
    - Çoklu kategorik değişkenler için One-Hot Encoding

    Args:
        df: Temizlenmiş veri seti

    Returns:
        tuple: (encoded DataFrame, encoding bilgileri dict)
    """
    df = df.copy()
    encoding_info = {}

    # Kategorik sütunları belirle
    cat_columns = df.select_dtypes(include=['object']).columns.tolist()
    print(f"Kategorik sütunlar: {cat_columns}")

    # Binary kategorik sütunlar (sadece 2 benzersiz değer)
    binary_cols = [col for col in cat_columns if df[col].nunique() == 2]

    # Çoklu kategorik sütunlar (2'den fazla benzersiz değer)
    multi_cols = [col for col in cat_columns if df[col].nunique() > 2]

    # Binary sütunları Label Encode et
    label_encoders = {}
    for col in binary_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
        print(f"  Label Encoded: {col} -> {list(le.classes_)}")

    encoding_info['label_encoders'] = label_encoders
    encoding_info['binary_cols'] = binary_cols

    # Çoklu kategorik sütunları One-Hot Encode et
    if multi_cols:
        df = pd.get_dummies(df, columns=multi_cols, drop_first=True, dtype=int)
        print(f"  One-Hot Encoded: {multi_cols}")

    encoding_info['multi_cols'] = multi_cols
    encoding_info['feature_columns'] = [c for c in df.columns if c != 'Churn']

    return df, encoding_info


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame,
                   numerical_cols: list) -> tuple:
    """
    Sayısal değişkenleri StandardScaler ile ölçekler.

    Args:
        X_train: Eğitim özellikleri
        X_test: Test özellikleri
        numerical_cols: Sayısal sütun isimleri

    Returns:
        tuple: (scaled X_train, scaled X_test, fitted scaler)
    """
    scaler = StandardScaler()

    # Sadece sayısal sütunları ölçekle
    cols_to_scale = [c for c in numerical_cols if c in X_train.columns]

    if cols_to_scale:
        X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
        X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])
        print(f"Ölçeklenen sütunlar: {cols_to_scale}")

    return X_train, X_test, scaler


def prepare_data(filepath: str, test_size: float = 0.2,
                 random_state: int = 42, use_smote: bool = False) -> dict:
    """
    Tam veri hazırlama pipeline'ı.

    Args:
        filepath: CSV dosya yolu
        test_size: Test seti oranı
        random_state: Rastgelelik seed'i
        use_smote: SMOTE kullanılsın mı (dengesiz veri için)

    Returns:
        dict: X_train, X_test, y_train, y_test, scaler, encoding_info
    """
    print("=" * 60)
    print("VERİ ÖN İŞLEME PIPELINE'I BAŞLIYOR")
    print("=" * 60)

    # 1. Veri yükleme
    print("\n[1/5] Veri yükleniyor...")
    df = load_data(filepath)

    # 2. Veri temizleme
    print("\n[2/5] Veri temizleniyor...")
    df = clean_data(df)

    # 3. Özellik encoding
    print("\n[3/5] Özellikler encode ediliyor...")
    df, encoding_info = encode_features(df)

    # 4. Train/Test split
    print("\n[4/5] Veri bölünüyor...")
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"  Eğitim seti: {X_train.shape[0]} örnek")
    print(f"  Test seti: {X_test.shape[0]} örnek")
    print(f"  Eğitim Churn oranı: {y_train.mean():.3f}")
    print(f"  Test Churn oranı: {y_test.mean():.3f}")

    # 5. Ölçekleme
    print("\n[5/5] Sayısal özellikler ölçekleniyor...")
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    X_train, X_test, scaler = scale_features(
        X_train.copy(), X_test.copy(), numerical_cols
    )

    # SMOTE (opsiyonel - dengesiz veri için)
    if use_smote:
        try:
            from imblearn.over_sampling import SMOTE
            smote = SMOTE(random_state=random_state)
            X_train, y_train = smote.fit_resample(X_train, y_train)
            print(f"\n  SMOTE uygulandı. Yeni eğitim seti boyutu: {X_train.shape[0]}")
            print(f"  Yeni Churn oranı: {y_train.mean():.3f}")
        except ImportError:
            print("\n  UYARI: imbalanced-learn kurulu değil, SMOTE atlanıyor.")

    print("\n" + "=" * 60)
    print("VERİ ÖN İŞLEME TAMAMLANDI")
    print("=" * 60)

    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'scaler': scaler,
        'encoding_info': encoding_info,
        'feature_columns': encoding_info['feature_columns']
    }


def preprocess_single_input(input_data: dict, encoding_info: dict,
                            scaler, feature_columns: list) -> pd.DataFrame:
    """
    API'den gelen tek bir müşteri verisini model için hazırlar.

    Args:
        input_data: Müşteri bilgileri (dict)
        encoding_info: Eğitimde kullanılan encoding bilgileri
        scaler: Eğitimde kullanılan scaler
        feature_columns: Eğitimde kullanılan özellik sütunları

    Returns:
        pd.DataFrame: Model için hazır veri
    """
    df = pd.DataFrame([input_data])

    # Binary sütunları Label Encode et
    for col, le in encoding_info['label_encoders'].items():
        if col in df.columns:
            df[col] = le.transform(df[col])

    # Çoklu kategorik sütunları One-Hot Encode et
    multi_cols = encoding_info.get('multi_cols', [])
    multi_cols_in_df = [c for c in multi_cols if c in df.columns]
    if multi_cols_in_df:
        df = pd.get_dummies(df, columns=multi_cols_in_df, drop_first=True, dtype=int)

    # Eksik sütunları 0 ile doldur (One-Hot encoding sonrası)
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


if __name__ == "__main__":
    # Test: Pipeline'ı çalıştır
    import os
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data',
                             'WA_Fn-UseC_-Telco-Customer-Churn.csv')
    result = prepare_data(data_path)
    print(f"\nÖzellik sayısı: {len(result['feature_columns'])}")
    print(f"Özellikler: {result['feature_columns']}")
