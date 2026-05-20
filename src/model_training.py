import os
import pandas as pd
import numpy as np
import joblib
import time
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from imblearn.over_sampling import SMOTE

def train_meta_learner():
    print("Model Eğitimi, Dinamik Ön İşleme ve Algoritma Yarıştırması Başlatılıyor...\n")
    
    # 1. Veri Yükleme
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    input_path = os.path.join(base_dir, 'data', 'processed', 'lcbench_features_clean.csv')
    model_dir = os.path.join(base_dir, 'models')
    os.makedirs(model_dir, exist_ok=True)
    
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Temizlenmiş veri bulunamadı: {input_path}. Lütfen önce data_preprocessing.py çalıştırın.")
        
    df = pd.read_csv(input_path)
    
    # X (Özellikler) ve y (Hedef) ayrımı
    X = df.drop(columns=['target_success'])
    y = df['target_success']
    
    # 2. Veriyi Train / Test Olarak Bölme (%80 Eğitim, %20 Test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    
    # 3. Dinamik Ön İşleme: Eksik Veri Doldurma (Imputation)
    imputer = SimpleImputer(strategy='median')
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)
    
    X_train = pd.DataFrame(X_train_imputed, columns=X.columns)
    X_test = pd.DataFrame(X_test_imputed, columns=X.columns)
    
    # 4. Dinamik Ön İşleme: SMOTE ile Sınıf Dengeleme
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    
    # 5. Algoritma Yarıştırması (Spot-Checking)
    models = {
        "LightGBM": LGBMClassifier(random_state=42, n_estimators=100, max_depth=7, verbose=-1),
        "RandomForest": RandomForestClassifier(random_state=42, n_estimators=100, max_depth=7, n_jobs=-1)
    }
    
    print("5-Katlı Çapraz Doğrulama (Cross-Validation) İşletiliyor...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    best_model_name = ""
    best_model_score = 0
    best_model = None
    
    for name, model in models.items():
        start_time = time.time()
        cv_scores = cross_val_score(model, X_train_smote, y_train_smote, cv=cv, scoring='roc_auc')
        end_time = time.time()
        
        mean_score = np.mean(cv_scores)
        print(f"-> {name} | Ortalama ROC-AUC: {mean_score:.4f} (+/- {np.std(cv_scores):.4f}) | Süre: {end_time - start_time:.2f} sn")
        
        if mean_score > best_model_score:
            best_model_score = mean_score
            best_model_name = name
            best_model = model

    print(f"\n ŞAMPİYON MODEL: {best_model_name} (Skor: {best_model_score:.4f})")
    
    # 6. Nihai Eğitimi Gerçekleştirme
    print(f"{best_model_name} tüm eğitim verisiyle eğitiliyor...")
    best_model.fit(X_train_smote, y_train_smote)
    
    # 7. Model Değerlendirmesi (Test Verisi Üzerinde)
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]
    
    print("-" * 40)
    print("Test Verisi Performans Metrikleri:")
    print(f"Doğruluk (Accuracy) : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Kesinlik (Precision): {precision_score(y_test, y_pred):.4f}")
    print(f"Duyarlılık (Recall) : {recall_score(y_test, y_pred):.4f}")
    print(f"F1-Skoru            : {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC Skoru       : {roc_auc_score(y_test, y_pred_proba):.4f}")
    print("-" * 40)
    
    # 8. Modeli ve Imputer'ı Kaydetme (XAI aşaması için gerekli)
    joblib.dump(best_model, os.path.join(model_dir, 'meta_model.pkl'))
    joblib.dump(imputer, os.path.join(model_dir, 'data_imputer.pkl'))
    
    X_test.to_csv(os.path.join(base_dir, 'data', 'processed', 'X_test_sample.csv'), index=False)
    
    print(f"\nİşlem Tamam! Şampiyon model ve dönüştürücüler 'models/' klasörüne kaydedildi.")

if __name__ == "__main__":
    train_meta_learner()