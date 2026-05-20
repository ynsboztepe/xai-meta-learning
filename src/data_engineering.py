import os
import json
import pandas as pd
import numpy as np
import sys

# src dizinini yola ekle
src_dir = os.path.dirname(os.path.abspath(__file__))
if src_dir not in sys.path:
    sys.path.append(src_dir)

from lcbench_api import Benchmark

def calculate_timeseries_stats(values, prefix, num_epochs=10):
    """İlk n epoch verisinden istatistiksel özellikler çıkarır."""
    # Eğer veri eksikse boş sözlük dön, atlanmasını sağlayacağız
    if not values or len(values) < num_epochs:
        return {}
    
    early_values = values[:num_epochs]
    
    return {
        f"{prefix}_mean": np.mean(early_values),
        f"{prefix}_std": np.std(early_values),
        f"{prefix}_min": np.min(early_values),
        f"{prefix}_max": np.max(early_values),
        f"{prefix}_momentum": early_values[-1] - early_values[0] # 10. epoch - 1. epoch farkı
    }

def process_lcbench_data():
    print("Veri mühendisliği süreci başlatılıyor...")
    
    # Yolları belirle
    base_dir = os.path.abspath(os.path.join(src_dir, '..'))
    data_path = os.path.join(base_dir, 'data', 'raw', 'data_2k.json')
    meta_path = os.path.join(base_dir, 'data', 'raw', 'metafeatures.json')
    output_path = os.path.join(base_dir, 'data', 'processed', 'lcbench_features.csv')
    
    # Orijinal API'yi başlat (Veri setini belleğe alır)
    print("Tam veri seti belleğe yükleniyor...")
    bench = Benchmark(data_dir=data_path, cache=False)
    
    # Meta özellikleri yükle (Opsiyonel: Eğer json formatındaysa)
    meta_features = {}
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            meta_features = json.load(f)
    
    dataset_names = bench.get_dataset_names()
    all_extracted_features = []
    
    print(f"Toplam {len(dataset_names)} veri seti üzerinde işlem yapılacak.")
    
    for dataset in dataset_names:
        # İlgili veri seti için dışsal meta özellikleri çek
        ds_meta = meta_features.get(dataset, {})
        
        # API içerisindeki data dictionary'sinden ilgili config key'lerini (ID'lerini) alıyoruz
        config_keys = list(bench.data[dataset].keys())
        
        for config_id in config_keys:
            try:
                # 1. Hiperparametreleri Çek (batch_size, learning_rate, momentum vb.)
                config = bench.get_config(dataset, config_id)
                
                # 2. Metrikleri Çek
                train_loss = bench.query(dataset_name=dataset, tag="Train/loss", config_id=config_id)
                
                # Doğrulama doğruluğu etiketi LCBench sürümlerinde değişebilir, güvenli çekim yapıyoruz
                try:
                    val_accuracy = bench.query(dataset_name=dataset, tag="Train/val_accuracy", config_id=config_id)
                except ValueError:
                    val_accuracy = bench.query(dataset_name=dataset, tag="Val/accuracy", config_id=config_id)
                
                # 50. epoch kontrolü (İndeks 49)
                if len(val_accuracy) < 50:
                    continue
                    
                final_acc = val_accuracy[49]
                
                # 3. İkili Etiketi Oluştur (Başarı barajı: %80 -> LCBench genellikle 0-100 skoru verir)
                is_successful = 1 if final_acc >= 80.0 else 0 
                
                # Satır bazlı veri iskeletini oluştur
                row_data = {
                    "dataset": dataset,
                    "config_id": config_id,
                    "target_success": is_successful,
                    "final_val_accuracy": final_acc
                }
                
                # Sözlükleri ana satıra entegre et
                row_data.update(config)
                if ds_meta:
                    row_data.update(ds_meta)
                
                # 4. İlk 10 Epoch İstatistiklerini Çıkar
                loss_stats = calculate_timeseries_stats(train_loss, "train_loss", num_epochs=10)
                acc_stats = calculate_timeseries_stats(val_accuracy, "val_acc", num_epochs=10)
                
                # Eğer ilk 10 epoch verisi eksikse veya çekilemediyse bu konfigürasyonu atla
                if not loss_stats or not acc_stats:
                    continue
                    
                row_data.update(loss_stats)
                row_data.update(acc_stats)
                
                all_extracted_features.append(row_data)
                
            except Exception as e:
                # Olası eksik veri log hatalarını tolere edip döngüye devam et
                continue

    # 5. DataFrame oluştur ve CSV olarak kaydet
    df = pd.DataFrame(all_extracted_features)
    
    # Processed klasörünü kontrol et ve kaydet
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"\nİşlem tamamlandı! Toplam {len(df)} geçerli konfigürasyon işlendi.")
    print(f"Özellik seti (Feature Set) şuraya kaydedildi: {output_path}")

if __name__ == "__main__":
    process_lcbench_data()