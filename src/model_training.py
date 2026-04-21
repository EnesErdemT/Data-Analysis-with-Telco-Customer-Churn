"""
Model Eğitimi ve Değerlendirme Modülü
======================================
Birden fazla makine öğrenmesi modeli eğitir, hiperparametre
optimizasyonu yapar ve en iyi modeli seçer.

Modeller:
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM

Metrikler:
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC
- Eğitim süresi (timing)
"""

import time
import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix
)

# XGBoost ve LightGBM
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("UYARI: xgboost kurulu değil.")

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("UYARI: lightgbm kurulu değil.")


def get_models_and_params() -> dict:
    """
    Eğitilecek modelleri ve hiperparametre arama uzaylarını döndürür.

    Returns:
        dict: Model adı -> (model nesnesi, parametre grid'i)
    """
    models = {}

    # 1. Logistic Regression
    models['Logistic Regression'] = {
        'model': LogisticRegression(max_iter=1000, random_state=42),
        'params': {
            'C': [0.01, 0.1, 1, 10],
            'solver': ['lbfgs', 'liblinear'],
            'class_weight': [None, 'balanced']
        }
    }

    # 2. Decision Tree
    models['Decision Tree'] = {
        'model': DecisionTreeClassifier(random_state=42),
        'params': {
            'max_depth': [3, 5, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'class_weight': [None, 'balanced']
        }
    }

    # 3. Random Forest
    models['Random Forest'] = {
        'model': RandomForestClassifier(random_state=42),
        'params': {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [2, 5],
            'class_weight': [None, 'balanced']
        }
    }

    # 4. Gradient Boosting
    models['Gradient Boosting'] = {
        'model': GradientBoostingClassifier(random_state=42),
        'params': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7]
        }
    }

    # 5. XGBoost
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = {
            'model': XGBClassifier(
                random_state=42,
                eval_metric='logloss',
                use_label_encoder=False
            ),
            'params': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'scale_pos_weight': [1, 3]
            }
        }

    # 6. LightGBM
    if LIGHTGBM_AVAILABLE:
        models['LightGBM'] = {
            'model': LGBMClassifier(random_state=42, verbose=-1),
            'params': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7, -1],
                'class_weight': [None, 'balanced']
            }
        }

    return models


def train_and_evaluate_model(name: str, model, params: dict,
                             X_train, y_train, X_test, y_test,
                             cv: int = 5) -> dict:
    """
    Tek bir modeli eğitir, hiperparametre optimizasyonu yapar
    ve değerlendirir.

    Args:
        name: Model adı
        model: Sklearn-uyumlu model nesnesi
        params: Hiperparametre arama uzayı
        X_train, y_train: Eğitim verisi
        X_test, y_test: Test verisi
        cv: Cross-validation sayısı

    Returns:
        dict: Model sonuçları (metrikler, en iyi parametreler, eğitilmiş model)
    """
    print(f"\n{'='*60}")
    print(f"  Model: {name}")
    print(f"{'='*60}")

    # Eğitim süresini ölç
    start_time = time.time()

    # GridSearchCV ile hiperparametre optimizasyonu
    grid_search = GridSearchCV(
        model, params, cv=cv, scoring='f1',
        n_jobs=-1, verbose=0
    )
    grid_search.fit(X_train, y_train)

    training_time = time.time() - start_time

    # En iyi model
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_

    print(f"  En iyi parametreler: {best_params}")
    print(f"  Eğitim süresi: {training_time:.2f} saniye")

    # Tahmin
    y_pred = best_model.predict(X_test)

    # Olasılık tahmini (ROC-AUC için)
    try:
        y_prob = best_model.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_prob)
    except Exception:
        y_prob = None
        roc_auc = None

    # Metrikler
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\n  Sonuçlar:")
    print(f"    Accuracy:  {accuracy:.4f}")
    print(f"    Precision: {precision:.4f}")
    print(f"    Recall:    {recall:.4f}")
    print(f"    F1-Score:  {f1:.4f}")
    if roc_auc is not None:
        print(f"    ROC-AUC:   {roc_auc:.4f}")
    print(f"    Süre:      {training_time:.2f}s")

    # Classification Report
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Kalan', 'Ayrılan']))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"  Confusion Matrix:")
    print(f"    {cm}")

    return {
        'name': name,
        'model': best_model,
        'best_params': best_params,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'training_time': training_time,
        'confusion_matrix': cm.tolist(),
        'y_pred': y_pred,
        'y_prob': y_prob
    }


def train_all_models(X_train, y_train, X_test, y_test, cv: int = 5) -> list:
    """
    Tüm modelleri eğitir ve değerlendirir.

    Args:
        X_train, y_train: Eğitim verisi
        X_test, y_test: Test verisi
        cv: Cross-validation sayısı

    Returns:
        list: Her model için sonuç dict'leri listesi
    """
    models_config = get_models_and_params()
    results = []

    print("\n" + "#" * 60)
    print("  MODEL EĞİTİMİ VE KARŞILAŞTIRMA")
    print("#" * 60)
    print(f"\nToplam {len(models_config)} model eğitilecek.\n")

    for name, config in models_config.items():
        result = train_and_evaluate_model(
            name, config['model'], config['params'],
            X_train, y_train, X_test, y_test, cv
        )
        results.append(result)

    return results


def compare_models(results: list) -> pd.DataFrame:
    """
    Model sonuçlarını karşılaştırma tablosu olarak döndürür.

    Args:
        results: Model sonuçları listesi

    Returns:
        pd.DataFrame: Karşılaştırma tablosu
    """
    comparison = []
    for r in results:
        comparison.append({
            'Model': r['name'],
            'Accuracy': round(r['accuracy'], 4),
            'Precision': round(r['precision'], 4),
            'Recall': round(r['recall'], 4),
            'F1-Score': round(r['f1_score'], 4),
            'ROC-AUC': round(r['roc_auc'], 4) if r['roc_auc'] else 'N/A',
            'Eğitim Süresi (s)': round(r['training_time'], 2)
        })

    df = pd.DataFrame(comparison)
    df = df.sort_values('F1-Score', ascending=False).reset_index(drop=True)

    print("\n" + "=" * 80)
    print("  MODEL KARŞILAŞTIRMA TABLOSU")
    print("=" * 80)
    print(df.to_string(index=False))
    print("=" * 80)

    return df


def select_and_save_best_model(results: list, save_dir: str,
                               encoding_info: dict, scaler,
                               feature_columns: list) -> dict:
    """
    En iyi modeli F1-Score'a göre seçer ve kaydeder.

    Args:
        results: Model sonuçları listesi
        save_dir: Modelin kaydedileceği klasör
        encoding_info: Encoding bilgileri
        scaler: Scaler nesnesi
        feature_columns: Özellik sütunları listesi

    Returns:
        dict: En iyi model bilgileri
    """
    # F1-Score'a göre sırala
    best_result = max(results, key=lambda x: x['f1_score'])

    print(f"\n{'*'*60}")
    print(f"  EN İYİ MODEL: {best_result['name']}")
    print(f"  F1-Score: {best_result['f1_score']:.4f}")
    print(f"  Accuracy: {best_result['accuracy']:.4f}")
    print(f"  ROC-AUC: {best_result['roc_auc']:.4f}" if best_result['roc_auc'] else "")
    print(f"{'*'*60}")

    # Model kaydetme
    os.makedirs(save_dir, exist_ok=True)

    model_path = os.path.join(save_dir, 'best_model.pkl')
    scaler_path = os.path.join(save_dir, 'scaler.pkl')
    encoding_path = os.path.join(save_dir, 'encoding_info.pkl')
    features_path = os.path.join(save_dir, 'feature_columns.pkl')
    metadata_path = os.path.join(save_dir, 'model_metadata.json')

    joblib.dump(best_result['model'], model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(encoding_info, encoding_path)
    joblib.dump(feature_columns, features_path)

    # Metadata
    metadata = {
        'model_name': best_result['name'],
        'best_params': {k: str(v) for k, v in best_result['best_params'].items()},
        'accuracy': best_result['accuracy'],
        'precision': best_result['precision'],
        'recall': best_result['recall'],
        'f1_score': best_result['f1_score'],
        'roc_auc': best_result['roc_auc'],
        'training_time': best_result['training_time'],
        'feature_columns': feature_columns
    }
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\n  Model kaydedildi: {model_path}")
    print(f"  Scaler kaydedildi: {scaler_path}")
    print(f"  Encoding bilgileri kaydedildi: {encoding_path}")
    print(f"  Metadata kaydedildi: {metadata_path}")

    return best_result


def run_full_pipeline(data_path: str, models_dir: str,
                      use_smote: bool = False) -> dict:
    """
    Tam eğitim pipeline'ını çalıştırır:
    1. Veri ön işleme
    2. Tüm modelleri eğitme
    3. Karşılaştırma
    4. En iyi modeli kaydetme

    Args:
        data_path: Veri dosyası yolu
        models_dir: Model kayıt klasörü
        use_smote: SMOTE kullan

    Returns:
        dict: Pipeline sonuçları
    """
    from data_preprocessing import prepare_data

    # 1. Veri hazırlama
    data = prepare_data(data_path, use_smote=use_smote)

    # 2. Tüm modelleri eğit
    results = train_all_models(
        data['X_train'], data['y_train'],
        data['X_test'], data['y_test']
    )

    # 3. Karşılaştırma tablosu
    comparison_df = compare_models(results)

    # 4. En iyi modeli seç ve kaydet
    best = select_and_save_best_model(
        results, models_dir,
        data['encoding_info'], data['scaler'],
        data['feature_columns']
    )

    # Karşılaştırma tablosunu da kaydet
    comparison_path = os.path.join(models_dir, 'model_comparison.csv')
    comparison_df.to_csv(comparison_path, index=False)
    print(f"\n  Karşılaştırma tablosu kaydedildi: {comparison_path}")

    return {
        'best_model': best,
        'all_results': results,
        'comparison': comparison_df,
        'data': data
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))

    data_path = os.path.join(os.path.dirname(__file__), '..', 'data',
                             'WA_Fn-UseC_-Telco-Customer-Churn.csv')
    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')

    pipeline_result = run_full_pipeline(data_path, models_dir, use_smote=False)
    print("\n\nPipeline tamamlandı!")
