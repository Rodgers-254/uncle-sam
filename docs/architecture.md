# Architecture

## Data Flow

```
User Input (Streamlit UI)
        │
        ▼
 uncle_sam/input_schema.py
   InsuranceInput validation
        │
        ▼
 uncle_sam/feature_builder.py
   build_feature_frame()
   → normalized 37-column DataFrame
        │
        ▼
 uncle_sam/artifact_loader.py
   load_bundle()
   → InsuranceBundle or None (fallback)
        │
        ▼
 uncle_sam/prediction_service.py
   run_inference()
   ├─ bundle mode: preprocessor.transform → frequency/severity/premium models
   └─ fallback mode: Poisson + Gamma actuarial rules
        │
        ▼
 uncle_sam/explanation_engine.py
   build_explanation()
   → summary text, top contributors, weather contribution
        │
        ▼
 app.py (Streamlit)
   Renders metrics, risk category, explanation, feature importance
```

## Module Responsibilities

### `settings.py`
Central configuration: repo root resolution, model artifact paths, model version string.
All paths are derived from `Path(__file__).resolve().parent.parent` — no hardcoded absolute paths.

### `input_schema.py`
- Defines `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `ALL_FEATURES` tuples.
- Defines `FEATURE_DEFAULTS` for UI pre-population.
- `InsuranceInput` Pydantic model validates and coerces raw user input.
- `RiskFactors` Pydantic model handles actuarial multipliers.

### `scenario_library.py`
Four pre-built scenarios (low-risk, high-frequency, high-severity, high-premium) with full input dictionaries ready to pass into `run_inference()`. Custom scenario passes through user form values directly.

### `feature_builder.py`
`build_feature_frame()` mirrors the training feature engineering:
- Extracts and coerces all 37 features from the raw payload dict.
- Handles optional weather/climate enrichment if provided.
- Derives computed features: `asset_log_value = log1p(asset_value)`, `claims_frequency_proxy = historical_claims / 12`.
- Returns a single-row `pd.DataFrame` in the exact column order expected by the sklearn preprocessor.

### `artifact_loader.py`
`load_bundle()` (LRU-cached, maxsize=1):
1. Try `models/insurance_bundle.pkl` — unified bundle containing preprocessor + 3 models.
2. If unavailable or invalid, fall back to loading individual component `.pkl` files.
3. If any required component is missing, return `None` (triggers actuarial fallback).

Returns an `InsuranceBundle` dataclass or `None`.

### `prediction_service.py`
`run_inference(features)`:
- Calls `build_feature_frame()` and `load_bundle()`.
- If bundle available: `preprocessor.transform` → `frequency_model.predict` + `severity_model.predict` + `premium_model.predict`.
- If bundle unavailable: deterministic Poisson frequency + Gamma severity fallback.
- Computes recommended minimum premium = `pure_premium * (1 + expense_loading + profit_margin + catastrophe_buffer)`.
- Calls `build_explanation()` for the narrative.
- Returns a structured result dict with `advisory_only: true`.

### `explanation_engine.py`
- `build_explanation()`: constructs the human-readable pricing narrative.
- `load_global_feature_importance()`: reads SHAP summary JSON for the global importance table.
- `risk_category()`: converts loss ratio to a named category (Low / Elevated / Moderate / High / Very High).

### `ui_helpers.py`
Stateless formatting helpers for Streamlit:
- `format_currency()`, `format_pct()` — display formatting.
- `risk_badge()`, `trend_badge()` — colored HTML badges.
- `render_feature_importance_table()` — converts importance list to display rows.
- `build_result_summary()` — extracts key display fields from raw result dict.

## Fallback Behaviour

When model artifacts are unavailable, `prediction_service.py` uses:

- **Frequency**: Poisson (or Negative Binomial if dispersion > 0.25) driven by `peril_factor`, `region_factor`, `volatility_factor`, climate risk, and claims history.
- **Severity**: Gamma distribution parameterized by `asset_value * base_damage_ratio * coverage_factor * climate_factor * inflation_factor`.
- **Premium**: `frequency * severity` (pure premium formula).

The fallback is clearly labelled in both the result dict (`fallback_used: true`) and the Streamlit UI.
