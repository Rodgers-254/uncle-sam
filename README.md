# Uncle Sam — Insurance ML Demo

> **This is a public demo repository for insurance ML interaction and model-serving patterns. It is not production insurance underwriting software.**

Uncle Sam demonstrates how to serve a legacy actuarial GLM ensemble through a clean Streamlit interface. It estimates claim frequency, claim severity, and insurance premium using scikit-learn Poisson, Gamma, and Tweedie regressors trained on synthetic data.

---

## What Uncle Sam Does

- Loads pre-trained insurance GLM artifacts (bundle or component files)
- Accepts insurance policy features as input
- Estimates:
  - Expected annual claim frequency
  - Expected claim severity
  - Pure premium (frequency × severity)
  - Recommended minimum premium (with expense, profit, and catastrophe loadings)
  - Risk trend and recommendation
- Explains top feature drivers using model coefficients and SHAP summary
- Provides plain-English explanations suitable for human review

---

## Model Artifact Status

| Artifact | Included | Notes |
|---|---|---|
| `insurance_bundle.pkl` | ✅ | Unified preprocessing + 3-model bundle |
| `insurance_preprocessor.pkl` | ✅ | Sklearn ColumnTransformer |
| `insurance_frequency_model.pkl` | ✅ | PoissonRegressor |
| `insurance_severity_model.pkl` | ✅ | GammaRegressor |
| `insurance_premium_model.pkl` | ✅ | TweedieRegressor |
| `insurance_feature_schema.json` | ✅ | Feature names and types |
| `insurance_metrics.json` | ✅ | Validation metrics |
| `insurance_shap_summary.json` | ✅ | Global feature importance |
| `insurance_model_card.md` | ✅ | Model documentation |
| `insurance_training_manifest.json` | ✅ | Sanitized training metadata |
| `insurance_dataset_snapshot.parquet` | ❌ | Excluded (private) |
| `insurance_run.log` | ❌ | Excluded (log file) |

---

## Repository Structure

```
uncle-sam/
├── app.py                        # Streamlit entry point
├── uncle_sam/
│   ├── settings.py               # Paths and runtime config
│   ├── input_schema.py           # Pydantic input model + feature list
│   ├── scenario_library.py       # Pre-built demo scenarios
│   ├── feature_builder.py        # Feature engineering pipeline
│   ├── artifact_loader.py        # Safe model loading (bundle + fallback)
│   ├── prediction_service.py     # Full inference pipeline
│   ├── explanation_engine.py     # Human-readable explanations
│   └── ui_helpers.py             # Streamlit formatting utilities
├── models/                       # Model artifacts (see table above)
├── docs/                         # Architecture, model card, release notes
├── examples/sample_inputs.json   # Ready-to-run example payloads
├── scripts/sanitize_scan.py      # Pre-commit sanitization scanner
└── tests/                        # pytest test suite
```

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/Rodgers-254/uncle-sam.git
cd uncle-sam
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Streamlit app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

### 3. Run tests

```bash
pytest -q
```

### 4. Run the sanitization scan

```bash
python scripts/sanitize_scan.py
```

---

## How the App Works

1. **Choose a scenario** from the sidebar: Low-Risk, High Frequency, High Severity, High Premium, or Custom.
2. **Edit input values** in the form — policy details, asset classification, risk scores, and actuarial multipliers.
3. **Click Run Prediction** to trigger the inference pipeline.
4. **View results**: claim frequency, severity, pure premium, recommended minimum premium, risk category, risk trend, recommendation, and plain-English explanation.
5. **Explore feature drivers**: instance-level contributions (when bundle is loaded) and global SHAP importance.

---

## How Model Artifacts Are Loaded

`uncle_sam/artifact_loader.py` attempts:

1. Load `models/insurance_bundle.pkl` as a unified bundle (preprocessor + 3 models).
2. If the bundle is missing or invalid, assemble from component `.pkl` files.
3. If any required component is missing, fall back to deterministic actuarial rules (Poisson + Gamma distributions, no ML).

The app clearly flags which mode is active.

---

## What to Customize

| File | What to change |
|---|---|
| `uncle_sam/scenario_library.py` | Add or edit demo scenarios |
| `uncle_sam/input_schema.py` | Adjust input fields, defaults, or validation |
| `uncle_sam/settings.py` | Change model paths or version string |
| `models/` | Drop in updated `.pkl` artifacts |
| `app.py` | Modify UI layout, add new tabs or visualizations |

---

## Limitations and Disclaimers

- **Demo only**: This repository demonstrates model-serving patterns on synthetic data.
- **Not underwriting software**: Outputs must not be used for binding insurance decisions without qualified human review and regulatory validation.
- **Synthetic training data**: Models were trained on 4,000 synthetic rows. Behaviour on real portfolios is unknown.
- **No regulatory compliance**: No actuarial certification or regulatory approval has been obtained.
- **No real customer data**: No real policyholder data is stored or processed anywhere in this repository.
- **Legacy artifacts**: Model artifacts are fixed legacy files. Retraining on real data requires a proper MLOps pipeline.

See `docs/limitations.md` for full detail.

---

## License

MIT — see [LICENSE](LICENSE).
