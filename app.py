import os
import io
import base64
import json
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, jsonify, send_from_directory

app = Flask(__name__)

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'meta_model.pkl')
IMPUTER_PATH = os.path.join(BASE_DIR, 'models', 'data_imputer.pkl')
TEST_DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'X_test_sample.csv')
CLEAN_DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'lcbench_features_clean.csv')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports', 'figures')

# --- Load model and artifacts at startup ---
print("📦 Model ve bileşenler yükleniyor...")
model = joblib.load(MODEL_PATH)
imputer = joblib.load(IMPUTER_PATH)
X_test = pd.read_csv(TEST_DATA_PATH)

# Feature names from the test data (what the model expects)
FEATURE_NAMES = list(X_test.columns)

# Hyperparameter features (user-facing, interpretable)
HYPERPARAMS = [
    'batch_size', 'max_dropout', 'cosine_annealing_T_max',
    'cosine_annealing_eta_min', 'max_units', 'learning_rate',
    'momentum', 'weight_decay'
]

# Early-epoch time series summary features
TIMESERIES_FEATURES = [
    'train_loss_mean', 'train_loss_std', 'train_loss_min', 'train_loss_max', 'train_loss_momentum',
    'val_acc_mean', 'val_acc_std', 'val_acc_min', 'val_acc_max', 'val_acc_momentum'
]

# Prepare SHAP explainer once
print("🧠 SHAP TreeExplainer hazırlanıyor...")
explainer = shap.TreeExplainer(model)
print("✅ Uygulama hazır!")


# --- Helper: get feature descriptions ---
FEATURE_DESCRIPTIONS = {
    'batch_size': 'Batch boyutu (eğitim partisi)',
    'max_dropout': 'Maksimum dropout oranı',
    'cosine_annealing_T_max': 'Cosine annealing T_max',
    'cosine_annealing_eta_min': 'Cosine annealing minimum LR',
    'max_units': 'Katman başına maksimum nöron',
    'learning_rate': 'Öğrenme hızı (learning rate)',
    'momentum': 'Momentum değeri',
    'weight_decay': 'Ağırlık azalması (weight decay)',
    'train_loss_mean': 'Eğitim kaybı ortalaması (ilk 10 epoch)',
    'train_loss_std': 'Eğitim kaybı std sapması',
    'train_loss_min': 'Eğitim kaybı minimum',
    'train_loss_max': 'Eğitim kaybı maksimum',
    'train_loss_momentum': 'Eğitim kaybı ivmesi (epoch 10 - epoch 1)',
    'val_acc_mean': 'Doğrulama doğruluğu ortalaması (ilk 10 epoch)',
    'val_acc_std': 'Doğrulama doğruluğu std sapması',
    'val_acc_min': 'Doğrulama doğruluğu minimum',
    'val_acc_max': 'Doğrulama doğruluğu maksimum',
    'val_acc_momentum': 'Doğrulama doğruluğu ivmesi',
}


# =============================================================================
# PRE-BUILT SCENARIOS (based on real data distributions)
# =============================================================================
def _build_scenario_from_test(idx, name, description, icon, tag):
    """Build a scenario dict from a real test sample."""
    row = X_test.iloc[idx]
    hp = {c: round(float(row[c]), 6) for c in HYPERPARAMS}
    ts = {c: round(float(row[c]), 4) for c in TIMESERIES_FEATURES}
    return {
        'id': f'scenario_{idx}',
        'name': name,
        'description': description,
        'icon': icon,
        'tag': tag,
        'test_index': idx,
        'hyperparams': hp,
        'timeseries': ts,
    }


def get_scenarios():
    """Return pre-built scenarios from actual test data — diverse outcomes."""
    # Find representative indices by prediction probability
    probs = model.predict_proba(X_test)[:, 1]

    # High success
    high_indices = np.where(probs > 0.999)[0]
    # Low success
    low_indices = np.where(probs < 0.001)[0]
    # Borderline
    border_indices = np.argsort(np.abs(probs - 0.5))[:50]

    scenarios = []

    # --- Scenario 1: Optimal ---
    if len(high_indices) > 0:
        idx = int(high_indices[0])
        scenarios.append(_build_scenario_from_test(
            idx,
            "Optimal Konfigürasyon",
            "Düşük batch, uygun LR, yüksek val_acc — modelin başarılı bulacağı ideal kurulum",
            "🏆", "success"
        ))

    # --- Scenario 2: Another success ---
    if len(high_indices) > 5:
        idx = int(high_indices[5])
        scenarios.append(_build_scenario_from_test(
            idx,
            "Hızlı Öğrenen Model",
            "İlk 10 epoch'ta yüksek ivme ve hızla düşen loss — güçlü öğrenme sinyali",
            "🚀", "success"
        ))

    # --- Scenario 3: Borderline ---
    if len(border_indices) > 0:
        idx = int(border_indices[0])
        scenarios.append(_build_scenario_from_test(
            idx,
            "Sınırda Karar (50/50)",
            "Model kararsız — başarı olasılığı ~%50, devam mı durdur mu belirsiz",
            "⚖️", "warning"
        ))

    # --- Scenario 4: Another borderline ---
    if len(border_indices) > 3:
        idx = int(border_indices[3])
        scenarios.append(_build_scenario_from_test(
            idx,
            "Yavaş Öğrenici",
            "Düşük ivme ama potansiyel var — model kıl payı başarabilir veya başarısız olabilir",
            "🐢", "warning"
        ))

    # --- Scenario 5: Failure ---
    if len(low_indices) > 0:
        idx = int(low_indices[0])
        scenarios.append(_build_scenario_from_test(
            idx,
            "Başarısız — Yüksek Loss",
            "Loss düşmüyor, val_acc çok düşük — erken durdurma önerilir",
            "📉", "danger"
        ))

    # --- Scenario 6: Another failure ---
    if len(low_indices) > 2:
        idx = int(low_indices[2])
        scenarios.append(_build_scenario_from_test(
            idx,
            "Başarısız — Kötü Hiperparametre",
            "Uyumsuz LR/batch kombinasyonu — model öğrenemiyor",
            "💥", "danger"
        ))

    return scenarios


CACHED_SCENARIOS = None

def _get_cached_scenarios():
    global CACHED_SCENARIOS
    if CACHED_SCENARIOS is None:
        CACHED_SCENARIOS = get_scenarios()
    return CACHED_SCENARIOS


# =============================================================================
# CORE PREDICTION HELPER
# =============================================================================
def _predict_single(input_df):
    """Run prediction + SHAP on a single-row DataFrame. Returns result dict."""
    prediction = int(model.predict(input_df)[0])
    probability = float(model.predict_proba(input_df)[0][1])

    shap_values = explainer.shap_values(input_df)
    if isinstance(shap_values, list):
        shap_vals = shap_values[1][0]
        expected_val = float(explainer.expected_value[1])
    else:
        shap_vals = shap_values[0]
        expected_val = float(explainer.expected_value)

    feature_importance = []
    for i, col in enumerate(FEATURE_NAMES):
        feature_importance.append({
            'feature': col,
            'shap_value': float(shap_vals[i]),
            'input_value': float(input_df.iloc[0][col]),
            'description': FEATURE_DESCRIPTIONS.get(col, col),
        })
    feature_importance.sort(key=lambda x: abs(x['shap_value']), reverse=True)

    shap_plot_b64 = generate_shap_force_plot(expected_val, shap_vals, input_df.iloc[0])

    return {
        'prediction': prediction,
        'prediction_label': 'BAŞARILI ✅' if prediction == 1 else 'BAŞARISIZ ❌',
        'probability': round(probability * 100, 2),
        'expected_value': expected_val,
        'top_features': feature_importance[:15],
        'shap_plot': shap_plot_b64,
    }


def _prepare_input(test_idx):
    """Prepare a single test sample as imputed DataFrame."""
    sample = X_test.iloc[test_idx]
    input_df = pd.DataFrame([sample.tolist()], columns=FEATURE_NAMES)
    input_imputed = imputer.transform(input_df)
    return pd.DataFrame(input_imputed, columns=FEATURE_NAMES)


# =============================================================================
# ROUTES
# =============================================================================
@app.route('/')
def index():
    """Ana sayfa"""
    return render_template('index.html')


@app.route('/api/features', methods=['GET'])
def get_features():
    """Return feature names and sample values for the form"""
    sample_row = X_test.iloc[0].to_dict()
    features_info = []
    for col in FEATURE_NAMES:
        features_info.append({
            'name': col,
            'sample_value': round(float(sample_row[col]), 6) if not pd.isna(sample_row[col]) else 0.0,
            'description': FEATURE_DESCRIPTIONS.get(col, col),
            'is_hyperparam': col in HYPERPARAMS,
            'is_timeseries': col in TIMESERIES_FEATURES,
        })
    return jsonify({
        'features': features_info,
        'total_features': len(FEATURE_NAMES),
        'hyperparams': HYPERPARAMS,
        'timeseries': TIMESERIES_FEATURES,
    })


@app.route('/api/scenarios', methods=['GET'])
def scenarios_endpoint():
    """Return pre-built scenarios for the prediction tab"""
    return jsonify({'scenarios': _get_cached_scenarios()})


@app.route('/api/predict', methods=['POST'])
def predict():
    """Take feature values and return prediction with SHAP explanation"""
    data = request.get_json()

    if 'features' not in data:
        return jsonify({'error': 'features alanı gerekli'}), 400

    try:
        feature_values = data['features']
        input_df = pd.DataFrame([feature_values], columns=FEATURE_NAMES)
        input_imputed = imputer.transform(input_df)
        input_df = pd.DataFrame(input_imputed, columns=FEATURE_NAMES)
        result = _predict_single(input_df)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict_sample', methods=['POST'])
def predict_sample():
    """Pick a sample from test set and predict"""
    data = request.get_json()
    idx = data.get('index', 0)

    if idx < 0 or idx >= len(X_test):
        return jsonify({'error': f'Geçersiz index. 0-{len(X_test)-1} arasında olmalı.'}), 400

    input_df = _prepare_input(idx)
    result = _predict_single(input_df)

    sample = X_test.iloc[idx]
    result['sample_values'] = {col: round(float(sample[col]), 6) for col in FEATURE_NAMES}
    result['sample_index'] = idx
    return jsonify(result)


@app.route('/api/predict_batch', methods=['POST'])
def predict_batch():
    """Predict multiple scenarios at once — for comparison view"""
    data = request.get_json()
    indices = data.get('indices', [])

    if not indices:
        return jsonify({'error': 'indices listesi gerekli'}), 400

    results = []
    for idx in indices:
        if idx < 0 or idx >= len(X_test):
            continue
        input_df = _prepare_input(idx)
        pred = int(model.predict(input_df)[0])
        prob = float(model.predict_proba(input_df)[0][1])

        sample = X_test.iloc[idx]
        hp = {c: round(float(sample[c]), 4) for c in HYPERPARAMS}
        ts = {c: round(float(sample[c]), 4) for c in TIMESERIES_FEATURES}

        results.append({
            'index': idx,
            'prediction': pred,
            'prediction_label': 'BAŞARILI' if pred == 1 else 'BAŞARISIZ',
            'probability': round(prob * 100, 2),
            'hyperparams': hp,
            'timeseries': ts,
        })

    # Generate comparison chart
    comparison_plot = generate_comparison_plot(results)

    return jsonify({'results': results, 'comparison_plot': comparison_plot})


@app.route('/api/dashboard', methods=['GET'])
def dashboard_data():
    """Return model performance metrics and dataset stats"""
    df = pd.read_csv(CLEAN_DATA_PATH)

    total_configs = len(df)
    success_count = int(df['target_success'].sum())
    fail_count = total_configs - success_count

    sample_size = min(200, len(X_test))
    X_sample = X_test.iloc[:sample_size]

    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_vals = shap_values[1]
    else:
        shap_vals = shap_values

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    global_importance = []
    for i, col in enumerate(FEATURE_NAMES):
        global_importance.append({
            'feature': col,
            'importance': float(mean_abs_shap[i]),
            'description': FEATURE_DESCRIPTIONS.get(col, col),
        })
    global_importance.sort(key=lambda x: x['importance'], reverse=True)

    summary_plot_b64 = generate_shap_summary_plot(shap_vals, X_sample)

    return jsonify({
        'total_configs': total_configs,
        'success_count': success_count,
        'fail_count': fail_count,
        'success_rate': round(success_count / total_configs * 100, 2),
        'test_size': len(X_test),
        'feature_count': len(FEATURE_NAMES),
        'global_importance': global_importance[:20],
        'summary_plot': summary_plot_b64,
        'model_type': 'LightGBM',
    })


@app.route('/api/test_samples', methods=['GET'])
def test_samples():
    """Return a list of test sample indices for quick testing"""
    count = min(50, len(X_test))
    samples = []
    for i in range(count):
        row = X_test.iloc[i]
        samples.append({
            'index': i,
            'batch_size': float(row['batch_size']),
            'learning_rate': round(float(row['learning_rate']), 6),
            'max_units': float(row['max_units']),
            'val_acc_mean': round(float(row['val_acc_mean']), 2),
        })
    return jsonify({'samples': samples, 'total': len(X_test)})


@app.route('/reports/figures/<path:filename>')
def serve_report(filename):
    """Serve existing report figures"""
    return send_from_directory(REPORTS_DIR, filename)


# =============================================================================
# PLOT GENERATORS
# =============================================================================
def generate_shap_force_plot(expected_value, shap_vals, instance):
    """Generate a SHAP waterfall-style bar plot and return as base64 image"""
    fig, ax = plt.subplots(figsize=(14, 7))

    feature_names = list(instance.index)
    abs_vals = np.abs(shap_vals)
    top_indices = np.argsort(abs_vals)[-15:][::-1]

    top_features = [feature_names[i] for i in top_indices]
    top_shap = [shap_vals[i] for i in top_indices]
    top_input = [instance.iloc[i] for i in top_indices]

    colors = ['#00c9a7' if v > 0 else '#ff6b6b' for v in top_shap]

    y_pos = np.arange(len(top_features))
    ax.barh(y_pos, top_shap, color=colors, edgecolor='none', height=0.6, alpha=0.9)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{f}\n({v:.4f})" for f, v in zip(top_features, top_input)], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('SHAP Değeri (Başarı tahminine etkisi)', fontsize=11, fontweight='bold')
    ax.set_title(f'Kök Neden Analizi — Beklenen Değer: {expected_value:.4f}', fontsize=13, fontweight='bold', pad=15)
    ax.axvline(x=0, color='#555', linewidth=0.8, linestyle='--')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.tick_params(left=False)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#00c9a7', label='Başarıya katkı (+)'),
        Patch(facecolor='#ff6b6b', label='Başarısızlığa katkı (−)')
    ]

    fig.patch.set_facecolor('#0f1923')
    ax.set_facecolor('#0f1923')
    ax.tick_params(colors='#e0e0e0')
    ax.xaxis.label.set_color('#e0e0e0')
    ax.title.set_color('#e0e0e0')
    for spine in ax.spines.values():
        spine.set_color('#333')
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10, framealpha=0.9,
              facecolor='#1a2634', edgecolor='#333', labelcolor='#e0e0e0')

    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


def generate_shap_summary_plot(shap_vals, X_sample):
    """Generate SHAP summary plot and return as base64 image"""
    fig, ax = plt.subplots(figsize=(14, 10))

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    top_indices = np.argsort(mean_abs)[-20:][::-1]

    top_features = [FEATURE_NAMES[i] for i in top_indices]
    top_importance = [mean_abs[i] for i in top_indices]

    max_val = max(top_importance)
    colors = [plt.cm.viridis(v / max_val * 0.8 + 0.1) for v in top_importance]

    y_pos = np.arange(len(top_features))
    ax.barh(y_pos, top_importance, color=colors, edgecolor='none', height=0.65, alpha=0.9)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_features, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel('Ortalama |SHAP Değeri| (Özellik Önemi)', fontsize=12, fontweight='bold')
    ax.set_title('Global Özellik Önem Sıralaması — SHAP Summary', fontsize=14, fontweight='bold', pad=15)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.tick_params(left=False)

    fig.patch.set_facecolor('#0f1923')
    ax.set_facecolor('#0f1923')
    ax.tick_params(colors='#e0e0e0')
    ax.xaxis.label.set_color('#e0e0e0')
    ax.title.set_color('#e0e0e0')
    for spine in ax.spines.values():
        spine.set_color('#333')

    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


def generate_comparison_plot(results):
    """Generate a horizontal bar chart comparing multiple scenario probabilities."""
    if not results:
        return None

    fig, ax = plt.subplots(figsize=(12, max(3, len(results) * 1.2)))

    names = [f"#{r['index']}" for r in results]
    probs = [r['probability'] for r in results]
    colors = ['#10b981' if p >= 50 else '#ef4444' for p in probs]

    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, probs, color=colors, edgecolor='none', height=0.55, alpha=0.9)

    for bar, prob in zip(bars, probs):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f'%{prob}', va='center', ha='left', fontsize=11,
                fontweight='bold', color='#e0e0e0')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=11, fontweight='600')
    ax.invert_yaxis()
    ax.set_xlabel('Başarı Olasılığı (%)', fontsize=12, fontweight='bold')
    ax.set_title('Senaryo Karşılaştırması', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlim(0, 110)
    ax.axvline(x=50, color='#f59e0b', linewidth=1.2, linestyle='--', alpha=0.6)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.tick_params(left=False)

    fig.patch.set_facecolor('#0f1923')
    ax.set_facecolor('#0f1923')
    ax.tick_params(colors='#e0e0e0')
    ax.xaxis.label.set_color('#e0e0e0')
    ax.title.set_color('#e0e0e0')
    for spine in ax.spines.values():
        spine.set_color('#333')

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


if __name__ == '__main__':
    app.run(debug=True, port=5000)
