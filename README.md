# 🧠 XAI Meta-Learning — Explainable Early Training Outcome Prediction

<div align="center">

**Predict whether a deep learning training run will succeed — before it finishes.**
**Understand *why* the model made that decision through SHAP-based root cause analysis.**

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-2.x-000000?style=for-the-badge&logo=flask&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Classifier-02569B?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-FF6F00?style=for-the-badge)

</div>

---

## 📌 Overview

This project applies **meta-learning** on the [LCBench](https://github.com/automl/LCBench) benchmark to predict whether a neural network training configuration will **succeed or fail** at epoch 50 — using only the **first 10 epochs** of training data.

### Key Capabilities

- **Early Stopping Advisor** — Analyzes loss/accuracy trends and hyperparameter configurations from the first 10 epochs to predict final training outcome, saving compute time and resources.
- **Explainable Decisions** — Uses SHAP (SHapley Additive exPlanations) to decompose every prediction into per-feature contributions, answering *"why did it fail?"* with concrete evidence.
- **Interactive Web Dashboard** — A Flask-powered dark-themed UI with three tabs: global model overview, single-configuration prediction with SHAP visualization, and a test data explorer.

---

## 🏗️ Project Structure

```
xai-meta-learning/
│
├── app.py                          # 🌐 Flask web server (main application)
├── main.py                         # 🚀 Pipeline entry point
├── requirements.txt                # 📦 Python dependencies
├── README.md                       # 📄 This file
│
├── src/                            # 🏭 ML Pipeline Modules
│   ├── lcbench_api.py              #    LCBench API wrapper
│   ├── data_engineering.py         #    Feature extraction from raw data
│   ├── data_preprocessing.py       #    Data cleaning & preprocessing
│   ├── model_training.py           #    Model training (LightGBM vs RandomForest)
│   └── xai_explainer.py            #    SHAP analysis & visualization
│
├── models/                         # 🤖 Trained Model Artifacts
│   ├── meta_model.pkl              #    LightGBM classifier (~352 KB)
│   └── data_imputer.pkl            #    SimpleImputer (~5 KB)
│
├── data/
│   ├── raw/                        # 📥 Raw Data
│   │   ├── data_2k.json            #    LCBench raw dataset (3.1 GB) ⚠️ not in repo
│   │   └── metafeatures.json       #    Dataset meta-features
│   └── processed/                  # 📊 Processed Data
│       ├── lcbench_features.csv    #    Extracted feature set (95 MB) ⚠️ not in repo
│       ├── lcbench_features_clean.csv  # Cleaned dataset (86 MB) ⚠️ not in repo
│       └── X_test_sample.csv       #    Test split (~27 MB, 14K samples)
│
├── templates/
│   └── index.html                  # 📄 Main page HTML template
├── static/
│   ├── css/style.css               # 🎨 Dark theme stylesheet
│   └── js/app.js                   # ⚡ Frontend JavaScript
│
├── notebooks/                      # 📓 Jupyter Notebooks
│   ├── data_analysis.ipynb         #    Exploratory data analysis (EDA)
│   └── feature_analysis.ipynb      #    Feature analysis & insights
│
└── reports/figures/                # 📈 Generated Visualizations
    ├── shap_summary_plot.png       #    Global SHAP summary plot
    └── shap_force_plot.html        #    Individual SHAP force plot (interactive)
```

---

## ⚙️ Installation

### Prerequisites

- **Python 3.8+**
- **pip** (Python package manager)

### 1. Clone the Repository

```bash
git clone https://github.com/ynsboztepe/xai-meta-learning.git
cd xai-meta-learning
```

### 2. Create and Activate a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Obtain Large Data Files

Due to GitHub's 100 MB file size limit, some large data files are excluded from the repository. The table below shows how to obtain them if needed:

| File | Size | Required For | How to Obtain |
|---|---|---|---|
| `data/raw/data_2k.json` | 3.1 GB | Running the full pipeline from scratch | Download from [LCBench](https://github.com/automl/LCBench) |
| `data/processed/lcbench_features.csv` | 95 MB | Optional (intermediate output) | `python src/data_engineering.py` |
| `data/processed/lcbench_features_clean.csv` | 86 MB | Dashboard tab (global statistics) | `python src/data_preprocessing.py` |

> **Note:** The **Prediction** and **Test Explorer** tabs work out of the box without the large files. Only the included `X_test_sample.csv` (27 MB) and model files are needed.

---

## 🚀 Running the Application

```bash
python app.py
```

On successful startup, you should see:

```
📦 Model ve bileşenler yükleniyor...
🧠 SHAP TreeExplainer hazırlanıyor...
✅ Uygulama hazır!
 * Serving Flask app 'app'
 * Debug mode: on
 * Running on http://127.0.0.1:5000
```

Open **[http://127.0.0.1:5000](http://127.0.0.1:5000)** in your browser.

---

## 🖥️ Application Tabs

### 1. 📊 Dashboard — Global Overview

- Success/failure distribution across 70,000+ configurations
- SHAP-based global feature importance ranking
- Model metadata and performance metrics

### 2. 🎯 Prediction — Configuration Testing

- **Pre-built Scenarios** — Test optimal, borderline, and failing configurations with one click
- **Manual Input** — Enter 8 hyperparameters + 10 time-series features to analyze your own configuration
- **SHAP Root Cause Analysis** — Visual breakdown of each feature's contribution to the prediction

### 3. 🔬 Test Data Explorer

- Browse 14,000 real configurations from the test set
- Click any configuration for instant prediction + SHAP analysis

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Main page (HTML interface) |
| `/api/dashboard` | GET | Dashboard statistics & global SHAP analysis |
| `/api/features` | GET | Feature names and sample values |
| `/api/scenarios` | GET | Pre-built scenario list |
| `/api/predict` | POST | Predict from manual feature input |
| `/api/predict_sample` | POST | Predict a specific test sample by index |
| `/api/predict_batch` | POST | Batch prediction for scenario comparison |
| `/api/test_samples` | GET | List of test samples (first 50) |

### Example Usage

```bash
# Predict a specific test sample
curl -X POST http://127.0.0.1:5000/api/predict_sample \
  -H "Content-Type: application/json" \
  -d '{"index": 42}'
```

---

## 🔄 ML Pipeline (Reproducing from Scratch)

To retrain the model or reprocess the dataset from scratch, run the pipeline steps in order:

```bash
# Step 1: Feature extraction from raw data (requires data_2k.json — 3.1 GB)
python src/data_engineering.py

# Step 2: Data cleaning and preprocessing
python src/data_preprocessing.py

# Step 3: Model training (LightGBM vs RandomForest spot-checking)
python src/model_training.py

# Step 4: SHAP analysis and report generation
python src/xai_explainer.py
```

> **Important:** Step 1 requires the `data/raw/data_2k.json` file (3.1 GB), which can be downloaded from the [LCBench](https://github.com/automl/LCBench) project.

---

## 🧪 Technical Details

| Component | Details |
|---|---|
| **Meta-Learner** | LightGBM Classifier (n_estimators=100, max_depth=7) |
| **Class Balancing** | SMOTE (Synthetic Minority Oversampling Technique) |
| **Missing Data** | SimpleImputer (median strategy) |
| **Explainability** | SHAP TreeExplainer |
| **Success Threshold** | val_accuracy ≥ 80% at epoch 50 |
| **Feature Count** | 128 (8 hyperparams + 10 time-series + 110 meta-features) |
| **Dataset** | LCBench — ~70,000 configurations across 35 datasets |
| **Backend** | Flask (Python) |
| **Frontend** | Vanilla HTML/CSS/JS (Dark theme) |

---

## 📝 License

This project is intended for academic and educational purposes.

---

## 🙏 Acknowledgements

- [LCBench](https://github.com/automl/LCBench) — Benchmark dataset for neural architecture search
- [SHAP](https://github.com/shap/shap) — Explainable AI library
- [LightGBM](https://github.com/microsoft/LightGBM) — Gradient boosting framework
