// === XAI Meta-Learning Flask App — Scenario-Based UI ===

const API = {
    features: '/api/features',
    predict: '/api/predict',
    predictSample: '/api/predict_sample',
    predictBatch: '/api/predict_batch',
    dashboard: '/api/dashboard',
    testSamples: '/api/test_samples',
    scenarios: '/api/scenarios',
};

let featuresData = null;
let scenariosData = null;

// === Tab Navigation ===
document.querySelectorAll('.nav-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
        btn.classList.add('active');
        const tab = btn.dataset.tab;
        document.getElementById('tab-' + tab).classList.add('active');
        if (tab === 'dashboard' && !document.getElementById('stat-total').dataset.loaded) loadDashboard();
        if (tab === 'predict' && !scenariosData) loadScenarios();
        if (tab === 'explorer' && !document.getElementById('sample-list').dataset.loaded) loadTestSamples();
    });
});

document.addEventListener('DOMContentLoaded', () => { loadDashboard(); });

// =====================================================================
// DASHBOARD
// =====================================================================
async function loadDashboard() {
    try {
        const res = await fetch(API.dashboard);
        const data = await res.json();
        animateCounter('stat-total', data.total_configs);
        animateCounter('stat-success', data.success_count);
        animateCounter('stat-fail', data.fail_count);
        document.getElementById('stat-rate').textContent = data.success_rate + '%';
        document.getElementById('stat-total').dataset.loaded = '1';
        document.getElementById('info-features').textContent = data.feature_count;
        document.getElementById('info-testsize').textContent = data.test_size + ' örnek';
        if (data.summary_plot) {
            document.getElementById('summary-plot-container').innerHTML =
                `<img src="data:image/png;base64,${data.summary_plot}" alt="SHAP Summary Plot">`;
        }
        const tbody = document.getElementById('importance-tbody');
        tbody.innerHTML = '';
        data.global_importance.forEach((f, i) => {
            const maxImp = data.global_importance[0].importance;
            const pct = (f.importance / maxImp * 100).toFixed(0);
            tbody.innerHTML += `<tr>
                <td style="color:var(--text-muted)">${i + 1}</td>
                <td><strong>${f.feature}</strong></td>
                <td style="color:var(--text-secondary);font-family:var(--font-sans);font-size:0.78rem">${f.description}</td>
                <td>${f.importance.toFixed(4)}</td>
                <td><div style="display:flex;align-items:center;gap:8px">
                    <div style="width:120px;height:6px;background:var(--bg-input);border-radius:3px;overflow:hidden">
                        <div style="width:${pct}%;height:100%;background:var(--gradient-primary);border-radius:3px;transition:width 0.6s ease"></div>
                    </div><span style="font-size:0.75rem;color:var(--text-muted)">${pct}%</span></div></td></tr>`;
        });
    } catch (e) { showToast('Dashboard yüklenemedi: ' + e.message, 'error'); }
}

// =====================================================================
// SCENARIOS (Predict Tab — Main Feature)
// =====================================================================
async function loadScenarios() {
    try {
        const [scenRes, featRes] = await Promise.all([fetch(API.scenarios), fetch(API.features)]);
        scenariosData = (await scenRes.json()).scenarios;
        featuresData = await featRes.json();
        renderScenarioCards(scenariosData);
        buildAdvancedForm(featuresData);
        document.getElementById('run-all-btn').style.display = 'inline-flex';
    } catch (e) { showToast('Senaryolar yüklenemedi: ' + e.message, 'error'); }
}

function renderScenarioCards(scenarios) {
    const grid = document.getElementById('scenario-grid');
    grid.innerHTML = '';
    scenarios.forEach((s, idx) => {
        const tagBadgeClass = s.tag === 'success' ? 'badge-success' : s.tag === 'danger' ? 'badge-danger' : 'badge-warning';
        const tagLabel = s.tag === 'success' ? 'Başarılı' : s.tag === 'danger' ? 'Başarısız' : 'Sınırda';
        const card = document.createElement('div');
        card.className = `scenario-card tag-${s.tag}`;
        card.dataset.index = idx;
        card.innerHTML = `
            <span class="scenario-card-tag"><span class="badge ${tagBadgeClass}">${tagLabel}</span></span>
            <div class="scenario-card-top">
                <span class="scenario-card-icon">${s.icon}</span>
                <span class="scenario-card-title">${s.name}</span>
            </div>
            <div class="scenario-card-desc">${s.description}</div>
            <div class="scenario-card-metrics">
                <div class="scenario-metric">
                    <div class="scenario-metric-label">Batch Size</div>
                    <div class="scenario-metric-value">${s.hyperparams.batch_size}</div>
                </div>
                <div class="scenario-metric">
                    <div class="scenario-metric-label">Learning Rate</div>
                    <div class="scenario-metric-value">${s.hyperparams.learning_rate}</div>
                </div>
                <div class="scenario-metric">
                    <div class="scenario-metric-label">Val Acc Mean</div>
                    <div class="scenario-metric-value">${s.timeseries.val_acc_mean}</div>
                </div>
                <div class="scenario-metric">
                    <div class="scenario-metric-label">Loss Momentum</div>
                    <div class="scenario-metric-value">${s.timeseries.train_loss_momentum}</div>
                </div>
            </div>`;
        card.addEventListener('click', () => analyzeScenario(s, card));
        grid.appendChild(card);
    });
}

async function analyzeScenario(scenario, cardEl) {
    // Highlight active card
    document.querySelectorAll('.scenario-card').forEach(c => c.classList.remove('active'));
    cardEl.classList.add('active');

    const detailCard = document.getElementById('detail-card');
    detailCard.style.display = 'block';
    document.getElementById('detail-title').textContent = `${scenario.icon} ${scenario.name}`;
    document.getElementById('detail-shap-plot').innerHTML = '<div class="loading-spinner"><div class="spinner"></div><p>SHAP analizi hesaplanıyor...</p></div>';
    document.getElementById('detail-tbody').innerHTML = '';

    // Show config overview
    const configEl = document.getElementById('detail-config');
    configEl.innerHTML = '';
    const allMetrics = { ...scenario.hyperparams, ...scenario.timeseries };
    const labels = {
        batch_size: 'Batch Size', max_dropout: 'Max Dropout', learning_rate: 'Learning Rate',
        momentum: 'Momentum', weight_decay: 'Weight Decay', max_units: 'Max Units',
        cosine_annealing_T_max: 'CA T_max', cosine_annealing_eta_min: 'CA Eta Min',
        train_loss_mean: 'Loss Mean', train_loss_std: 'Loss Std', train_loss_min: 'Loss Min',
        train_loss_max: 'Loss Max', train_loss_momentum: 'Loss Δ', val_acc_mean: 'Acc Mean',
        val_acc_std: 'Acc Std', val_acc_min: 'Acc Min', val_acc_max: 'Acc Max', val_acc_momentum: 'Acc Δ',
    };
    for (const [key, val] of Object.entries(allMetrics)) {
        configEl.innerHTML += `<div class="detail-config-item">
            <div class="detail-config-label">${labels[key] || key}</div>
            <div class="detail-config-value">${typeof val === 'number' ? val.toFixed(4) : val}</div>
        </div>`;
    }

    // Scroll to detail
    detailCard.scrollIntoView({ behavior: 'smooth', block: 'start' });

    try {
        const res = await fetch(API.predictSample, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ index: scenario.test_index })
        });
        const result = await res.json();
        if (result.error) { showToast(result.error, 'error'); return; }
        displayPrediction(result, 'detail-badge', 'detail-icon', 'detail-text', 'detail-prob', 'detail-prob-fill', 'detail-shap-plot', 'detail-tbody');
    } catch (e) { showToast('Analiz hatası: ' + e.message, 'error'); }
}

// Close detail
document.getElementById('detail-close').addEventListener('click', () => {
    document.getElementById('detail-card').style.display = 'none';
    document.querySelectorAll('.scenario-card').forEach(c => c.classList.remove('active'));
});

// =====================================================================
// BATCH COMPARISON
// =====================================================================
document.getElementById('run-all-btn').addEventListener('click', async () => {
    if (!scenariosData) return;
    const btn = document.getElementById('run-all-btn');
    btn.disabled = true;
    btn.innerHTML = '<div class="spinner" style="width:18px;height:18px;border-width:2px"></div> Hesaplanıyor...';

    const indices = scenariosData.map(s => s.test_index);
    try {
        const res = await fetch(API.predictBatch, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ indices })
        });
        const data = await res.json();
        if (data.error) { showToast(data.error, 'error'); return; }

        const batchCard = document.getElementById('batch-results-card');
        batchCard.style.display = 'block';

        // Comparison plot
        if (data.comparison_plot) {
            document.getElementById('comparison-plot-container').innerHTML =
                `<img src="data:image/png;base64,${data.comparison_plot}" alt="Senaryo Karşılaştırması">`;
        }

        // Batch table
        const tbody = document.getElementById('batch-tbody');
        tbody.innerHTML = '';
        data.results.forEach((r, i) => {
            const scenario = scenariosData.find(s => s.test_index === r.index);
            const label = scenario ? `${scenario.icon} ${scenario.name}` : `#${r.index}`;
            const cls = r.prediction === 1 ? 'shap-positive' : 'shap-negative';
            tbody.innerHTML += `<tr>
                <td style="font-family:var(--font-sans);font-weight:600">${label}</td>
                <td>${r.hyperparams.batch_size}</td>
                <td>${r.hyperparams.learning_rate}</td>
                <td>${r.timeseries.val_acc_mean}</td>
                <td>${r.timeseries.val_acc_max}</td>
                <td>${r.timeseries.train_loss_momentum}</td>
                <td class="${cls}" style="font-weight:700">${r.prediction_label}</td>
                <td style="font-weight:700">%${r.probability}</td>
            </tr>`;
        });

        batchCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } catch (e) { showToast('Karşılaştırma hatası: ' + e.message, 'error'); }
    finally {
        btn.disabled = false;
        btn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg> Tüm Senaryoları Karşılaştır`;
    }
});

// =====================================================================
// PIPELINE BANNER
// =====================================================================
document.getElementById('pipeline-close').addEventListener('click', () => {
    document.getElementById('pipeline-banner').classList.add('hidden');
});

// =====================================================================
// ADVANCED MANUAL INPUT
// =====================================================================
document.getElementById('advanced-toggle').addEventListener('click', function() {
    const body = document.getElementById('advanced-body');
    body.classList.toggle('collapsed');
    this.classList.toggle('expanded');
});

document.getElementById('meta-toggle').addEventListener('click', function() {
    const wrapper = document.getElementById('meta-inputs-wrapper');
    wrapper.classList.toggle('collapsed');
    this.classList.toggle('expanded');
});

function buildAdvancedForm(data) {
    const hpContainer = document.getElementById('hyperparam-inputs');
    const tsContainer = document.getElementById('timeseries-inputs');
    const metaContainer = document.getElementById('meta-inputs');
    hpContainer.innerHTML = ''; tsContainer.innerHTML = ''; metaContainer.innerHTML = '';
    let metaCount = 0;
    data.features.forEach(f => {
        const html = `<div class="form-group">
            <label for="feat-${f.name}" title="${f.description}">${f.name}</label>
            <input type="number" id="feat-${f.name}" name="${f.name}" value="${f.sample_value}" step="any">
        </div>`;
        if (f.is_hyperparam) hpContainer.innerHTML += html;
        else if (f.is_timeseries) tsContainer.innerHTML += html;
        else { metaContainer.innerHTML += html; metaCount++; }
    });
    document.getElementById('meta-count').textContent = metaCount;
}

document.getElementById('predict-btn').addEventListener('click', async () => {
    if (!featuresData) { showToast('Özellik verileri henüz yüklenmedi', 'error'); return; }
    const btn = document.getElementById('predict-btn');
    btn.disabled = true;
    btn.innerHTML = '<div class="spinner" style="width:18px;height:18px;border-width:2px"></div> Hesaplanıyor...';
    const values = featuresData.features.map(f => {
        const input = document.getElementById('feat-' + f.name);
        return input ? parseFloat(input.value) || 0 : 0;
    });
    try {
        const res = await fetch(API.predict, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ features: values })
        });
        const result = await res.json();
        if (result.error) { showToast(result.error, 'error'); return; }
        const detailCard = document.getElementById('detail-card');
        detailCard.style.display = 'block';
        document.getElementById('detail-title').textContent = '🔬 Manuel Tahmin Sonucu';
        document.getElementById('detail-config').innerHTML = '';
        displayPrediction(result, 'detail-badge', 'detail-icon', 'detail-text', 'detail-prob', 'detail-prob-fill', 'detail-shap-plot', 'detail-tbody');
        detailCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } catch (e) { showToast('Tahmin hatası: ' + e.message, 'error'); }
    finally {
        btn.disabled = false;
        btn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg> Tahmin Yap & Analiz Et`;
    }
});

// =====================================================================
// TEST DATA EXPLORER
// =====================================================================
async function loadTestSamples() {
    try {
        const res = await fetch(API.testSamples);
        const data = await res.json();
        const list = document.getElementById('sample-list');
        list.dataset.loaded = '1';
        list.innerHTML = '';
        document.getElementById('sample-count').textContent = data.total + ' toplam';
        data.samples.forEach(s => {
            const item = document.createElement('div');
            item.className = 'sample-item';
            item.innerHTML = `<span class="sample-idx">#${s.index}</span>
                <span class="sample-info"><span>BS:${s.batch_size}</span><span>LR:${s.learning_rate}</span><span>Acc:${s.val_acc_mean}</span></span>`;
            item.addEventListener('click', () => predictExplorerSample(s.index, item));
            list.appendChild(item);
        });
    } catch (e) { showToast('Test verileri yüklenemedi: ' + e.message, 'error'); }
}

async function predictExplorerSample(idx, element) {
    document.querySelectorAll('.sample-item').forEach(el => el.classList.remove('active'));
    element.classList.add('active');
    const card = document.getElementById('explorer-result-card');
    card.style.display = 'block';
    document.getElementById('explorer-sample-badge').textContent = 'Konfigürasyon #' + idx;
    document.getElementById('explorer-shap-plot').innerHTML = '<div class="loading-spinner"><div class="spinner"></div><p>SHAP analizi hesaplanıyor...</p></div>';
    try {
        const res = await fetch(API.predictSample, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ index: idx })
        });
        const result = await res.json();
        if (result.error) { showToast(result.error, 'error'); return; }
        displayPrediction(result, 'explorer-badge', 'explorer-icon', 'explorer-text', 'explorer-prob', 'explorer-prob-fill', 'explorer-shap-plot', 'explorer-tbody');
    } catch (e) { showToast('Tahmin hatası: ' + e.message, 'error'); }
}

// =====================================================================
// SHARED: Display prediction result
// =====================================================================
function displayPrediction(result, badgeId, iconId, textId, probValId, probFillId, plotId, tbodyId) {
    const badge = document.getElementById(badgeId);
    badge.className = 'prediction-badge ' + (result.prediction === 1 ? 'success' : 'fail');
    document.getElementById(iconId).textContent = result.prediction === 1 ? '✅' : '❌';
    document.getElementById(textId).textContent = result.prediction === 1 ? 'BAŞARILI' : 'BAŞARISIZ';
    document.getElementById(probValId).textContent = result.probability + '%';
    const fill = document.getElementById(probFillId);
    fill.className = 'probability-fill ' + (result.probability >= 50 ? 'high' : 'low');
    setTimeout(() => { fill.style.width = result.probability + '%'; }, 100);

    if (result.shap_plot) {
        document.getElementById(plotId).innerHTML =
            `<img src="data:image/png;base64,${result.shap_plot}" alt="SHAP Kök Neden Analizi">`;
    }

    const tbody = document.getElementById(tbodyId);
    tbody.innerHTML = '';
    const topFeatures = result.top_features || [];
    const maxShap = topFeatures.length > 0 ? Math.max(...topFeatures.map(f => Math.abs(f.shap_value))) : 1;
    topFeatures.forEach((f, i) => {
        const isPos = f.shap_value > 0;
        const pct = Math.min((Math.abs(f.shap_value) / maxShap) * 100, 100).toFixed(0);
        tbody.innerHTML += `<tr>
            <td style="color:var(--text-muted)">${i + 1}</td>
            <td><strong>${f.feature}</strong></td>
            <td>${f.input_value.toFixed(4)}</td>
            <td class="${isPos ? 'shap-positive' : 'shap-negative'}">${isPos ? '+' : ''}${f.shap_value.toFixed(4)}</td>
            <td><span class="impact-bar ${isPos ? 'positive' : 'negative'}" style="width:${pct}px"></span></td>
        </tr>`;
    });
}

// =====================================================================
// UTILITY
// =====================================================================
function animateCounter(id, target) {
    const el = document.getElementById(id);
    let current = 0;
    const step = Math.max(1, Math.floor(target / 40));
    const interval = setInterval(() => {
        current += step;
        if (current >= target) { current = target; clearInterval(interval); }
        el.textContent = current.toLocaleString('tr-TR');
    }, 25);
}

function showToast(message, type = 'error') {
    const container = document.getElementById('toast-container');
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => { toast.style.opacity = '0'; setTimeout(() => toast.remove(), 300); }, 4000);
}
