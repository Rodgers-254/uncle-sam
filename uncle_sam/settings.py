"""Central path and runtime configuration for Uncle Sam."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"

MODEL_VERSION = "insurance_glm_demo_v1"
INFERENCE_CACHE_TTL_SECONDS = 300

BUNDLE_PATH = MODELS_DIR / "insurance_bundle.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "insurance_preprocessor.pkl"
FREQUENCY_MODEL_PATH = MODELS_DIR / "insurance_frequency_model.pkl"
SEVERITY_MODEL_PATH = MODELS_DIR / "insurance_severity_model.pkl"
PREMIUM_MODEL_PATH = MODELS_DIR / "insurance_premium_model.pkl"
FEATURE_SCHEMA_PATH = MODELS_DIR / "insurance_feature_schema.json"
METRICS_PATH = MODELS_DIR / "insurance_metrics.json"
SHAP_SUMMARY_PATH = MODELS_DIR / "insurance_shap_summary.json"
