# 🛡️ SaferCyber — AI-Based Cyber Threat Detection Framework

An AI-powered system that detects and classifies network intrusions using machine learning, wrapped in an interactive Streamlit app with explainability and reporting.

## Overview
- Trains and compares 3 models: **Random Forest, SVM, XGBoost**
- Classifies network traffic as **Benign** or a specific **attack type**
- Explains predictions using **SHAP**
- Deployed as a 6-page interactive web app, not just a notebook

## Dataset
- **CICIDS2017 (Cleaned)** — [Kaggle link](https://www.kaggle.com/datasets/ericanacletoribeiro/cicids2017-cleaned-and-preprocessed)
- ~2.52M records, 52 network flow features
- ⚠️ Not included in this repo — download separately and place in `dataset/`

## Pipeline
`Clean → Encode labels → Scale features → Train/test split (80/20) → Train 3 models → Evaluate → Serve via app`

## Models
| Model | Strength |
|---|---|
| Random Forest | Robust, fast, interpretable |
| SVM | Strong boundaries in high-dim space |
| XGBoost | Best accuracy on tabular data |

## App Features
| Page | Purpose |
|---|---|
| 🏠 Home | Project overview |
| 🔍 Threat Detection | Upload CSV → classify traffic |
| 📊 Model Comparison | Accuracy/precision/recall/F1 across models |
| 🧠 Explainability | SHAP-based feature impact per prediction |
| ⏱️ Real-Time Simulation | Row-by-row live traffic replay |
| 📄 Reports | One-click PDF export |

## Tech Stack
Python · pandas · scikit-learn · XGBoost · SHAP · Streamlit · joblib · fpdf2

## Setup
```bash
git clone https://github.com/stavanjha/SaferCyber-AI-Based-Cyber-Threat-Detection-Framework-using-Random-Forest-SVM-and-XGBoost.git
cd SaferCyber-AI-Based-Cyber-Threat-Detection-Framework-using-Random-Forest-SVM-and-XGBoost
pip install streamlit pandas numpy scikit-learn xgboost shap fpdf2 matplotlib joblib
```
1. Download `cicids2017_cleaned.csv` from Kaggle → place in `dataset/`
2. Run `Cyber_Threat_Detection_Model_Training.ipynb` (generates `models/`)
3. Launch: `streamlit run app.py`

## Limitations
- Class imbalance in source data
- Can't detect true zero-day attacks (supervised only)
- SVM trained on a sample, not full dataset, for feasibility

## Future Scope
- Deep learning (LSTM/Transformer) for sequential pattern detection
- Autoencoder-based anomaly detection
- Continuous retraining pipeline

## License
MIT — see [LICENSE](LICENSE)

## Author
**Stavan Jha** — B.Tech CSE, AKTU
