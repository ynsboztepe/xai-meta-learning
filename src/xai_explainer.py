import os
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

def run_xai_analysis():
    print("🔍 Açıklanabilir Yapay Zeka (SHAP) Analizi Başlatılıyor...\n")
    
    # Yolları belirle
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    model_path = os.path.join(base_dir, 'models', 'meta_model.pkl')
    data_path = os.path.join(base_dir, 'data', 'processed', 'X_test_sample.csv')
    reports_dir = os.path.join(base_dir, 'reports', 'figures')
    
    os.makedirs(reports_dir, exist_ok=True)
    
    # Model ve test verisini yükle
    if not os.path.exists(model_path) or not os.path.exists(data_path):
        raise FileNotFoundError("Model veya test verisi bulunamadı! Önce model_training.py çalıştırılmalı.")
        
    print("📦 Model ve test verisi yükleniyor...")
    model = joblib.load(model_path)
    X_test = pd.read_csv(data_path)
    
    # SHAP Explainer başlat (Ağaç tabanlı modeller için en hızlı ve kesin yöntem TreeExplainer'dır)
    print("🧠 SHAP TreeExplainer başlatılıyor ve Shapley değerleri hesaplanıyor...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    # LightGBM ikili sınıflandırmada (binary classification) shap_values bazen her iki sınıf için liste döner.
    # Biz hedef sınıf (1 = Başarılı) olanı almalıyız.
    if isinstance(shap_values, list):
        shap_values_target = shap_values[1]
        expected_value = explainer.expected_value[1]
    else:
        shap_values_target = shap_values
        expected_value = explainer.expected_value
        
    # ---------------------------------------------------------
    # 1. ÖZET GRAFİĞİ (Summary Plot) - Veri Sızıntısı Kontrolü
    # ---------------------------------------------------------
    print("📊 Summary Plot (Özet Grafiği) oluşturuluyor...")
    plt.figure(figsize=(12, 8))
    # show=False diyerek ekranda belirmesini engelliyor, doğrudan PNG olarak kaydediyoruz
    shap.summary_plot(shap_values_target, X_test, show=False)
    summary_plot_path = os.path.join(reports_dir, 'shap_summary_plot.png')
    plt.savefig(summary_plot_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"✅ Özet grafiği kaydedildi: {summary_plot_path}")
    
    # ---------------------------------------------------------
    # 2. KÖK NEDEN ANALİZİ (Force Plot) - Tekil İnceleme
    # ---------------------------------------------------------
    # Test setinden modelin kararını incelemek için rastgele bir örnek seçiyoruz (Örn: 0. indeks)
    instance_idx = 0
    print(f"🎯 Kök Neden Analizi: Test verisindeki {instance_idx}. konfigürasyon için Force Plot oluşturuluyor...")
    
    # Force Plot interaktif bir JavaScript grafiği olduğu için HTML olarak kaydediyoruz
    force_plot = shap.force_plot(
        expected_value,
        shap_values_target[instance_idx, :],
        X_test.iloc[instance_idx, :],
        matplotlib=False
    )
    
    force_plot_path = os.path.join(reports_dir, 'shap_force_plot.html')
    shap.save_html(force_plot_path, force_plot)
    print(f"✅ Kuvvet grafiği (Force Plot) kaydedildi: {force_plot_path}")
    
    print("\n🎉 XAI Analizi Tamamlandı! Lütfen 'reports/figures' klasöründeki çıktıları inceleyin.")

if __name__ == "__main__":
    run_xai_analysis()