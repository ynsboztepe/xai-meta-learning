import os
import pandas as pd
import numpy as np

def run_static_preprocessing():
    print("Statik Ön İşleme Başlatılıyor...")
    
    # Yolları belirle
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    input_path = os.path.join(base_dir, 'data', 'processed', 'lcbench_features.csv')
    output_path = os.path.join(base_dir, 'data', 'processed', 'lcbench_features_clean.csv')
    
    # Veriyi Oku
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Veri bulunamadı: {input_path}. Önce data_engineering.py çalıştırılmalı.")
        
    df = pd.read_csv(input_path)
    initial_shape = df.shape
    print(f"Orijinal Veri Boyutu: {initial_shape[0]} satır, {initial_shape[1]} sütun")
    
    # 1. VERİ SIZINTISINI (DATA LEAKAGE) VE ID'LERİ ENGELLEME
    # dataset ve config_id model eğitimi için anlamsızdır.
    # final_val_accuracy ise doğrudan hedefi ele veren bir kopya (leakage) sütunudur.
    columns_to_drop = ['dataset', 'config_id', 'final_val_accuracy']
    existing_cols_to_drop = [col for col in columns_to_drop if col in df.columns]
    df.drop(columns=existing_cols_to_drop, inplace=True)
    
    # 2. VERİ TİPİ DÜZELTMELERİ
    # Sonsuz değerleri (Infinity) NaN değerlere çevir (Modelin hata vermemesi için)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    # Eğer metinsel (object) kategorik sütunlar varsa (örn: optimizer='adam'), onları sayısal koda çevirelim
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    if len(categorical_cols) > 0:
        print(f"Kategorik değişkenler tespit edildi ve dönüştürülüyor: {list(categorical_cols)}")
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # Temizlenmiş veriyi kaydet
    df.to_csv(output_path, index=False)
    
    final_shape = df.shape
    print(f"Statik ön işleme tamamlandı!")
    print(f"Kaldırılan/Dönüştürülen Sütunlar Sonrası Veri Boyutu: {final_shape[0]} satır, {final_shape[1]} sütun")
    print(f"Temizlenmiş Veri Kaydedildi: {output_path}")

if __name__ == "__main__":
    run_static_preprocessing()