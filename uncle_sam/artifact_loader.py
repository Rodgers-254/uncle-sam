"""Load model artifacts safely from the models/ directory."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib

from uncle_sam.settings import (
    BUNDLE_PATH,
    FEATURE_SCHEMA_PATH,
    FREQUENCY_MODEL_PATH,
    METRICS_PATH,
    MODEL_VERSION,
    PREMIUM_MODEL_PATH,
    PREPROCESSOR_PATH,
    SEVERITY_MODEL_PATH,
    SHAP_SUMMARY_PATH,
)

log = logging.getLogger(__name__)


@dataclass
class InsuranceBundle:
    preprocessor: Any
    frequency_model: Any
    severity_model: Any
    premium_model: Any
    feature_columns: List[str]
    numeric_features: List[str]
    categorical_features: List[str]
    transformed_feature_names: List[str]
    model_version: str = MODEL_VERSION
    run_id: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@lru_cache(maxsize=1)
def load_bundle() -> Optional[InsuranceBundle]:
    """Attempt to load the unified insurance bundle. Returns None if unavailable."""
    if not BUNDLE_PATH.exists():
        log.info("insurance_bundle.pkl not found at %s; will try component artifacts.", BUNDLE_PATH)
        return _load_components()

    try:
        raw = joblib.load(BUNDLE_PATH)
        if hasattr(raw, "preprocessor") and hasattr(raw, "frequency_model"):
            bundle = InsuranceBundle(
                preprocessor=raw.preprocessor,
                frequency_model=raw.frequency_model,
                severity_model=raw.severity_model,
                premium_model=raw.premium_model,
                feature_columns=list(getattr(raw, "feature_columns", [])),
                numeric_features=list(getattr(raw, "numeric_features", [])),
                categorical_features=list(getattr(raw, "categorical_features", [])),
                transformed_feature_names=list(getattr(raw, "transformed_feature_names", [])),
                model_version=getattr(raw, "model_version", MODEL_VERSION),
                run_id=getattr(raw, "run_id", None),
                metrics=dict(getattr(raw, "metrics", {})),
                metadata=dict(getattr(raw, "metadata", {})),
            )
            log.info("Loaded insurance bundle version=%s", bundle.model_version)
            return bundle
        log.warning("Bundle shape unexpected; trying component artifacts.")
        return _load_components()
    except Exception as exc:
        log.error("Failed to load insurance_bundle.pkl: %s", exc)
        return _load_components()


def _load_components() -> Optional[InsuranceBundle]:
    """Assemble a bundle from individual model artifact files."""
    required = {
        "preprocessor": PREPROCESSOR_PATH,
        "frequency_model": FREQUENCY_MODEL_PATH,
        "severity_model": SEVERITY_MODEL_PATH,
        "premium_model": PREMIUM_MODEL_PATH,
    }
    missing = [name for name, path in required.items() if not path.exists()]
    if missing:
        log.warning("Missing component artifacts: %s — fallback pricing will be used.", missing)
        return None

    try:
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        frequency_model = joblib.load(FREQUENCY_MODEL_PATH)
        severity_model = joblib.load(SEVERITY_MODEL_PATH)
        premium_model = joblib.load(PREMIUM_MODEL_PATH)
    except Exception as exc:
        log.error("Error loading component artifacts: %s", exc)
        return None

    schema = _load_json_safe(FEATURE_SCHEMA_PATH)
    numeric_features = schema.get("numeric_features", []) if schema else []
    categorical_features = schema.get("categorical_features", []) if schema else []
    all_features = schema.get("all_features", numeric_features + categorical_features) if schema else []

    bundle = InsuranceBundle(
        preprocessor=preprocessor,
        frequency_model=frequency_model,
        severity_model=severity_model,
        premium_model=premium_model,
        feature_columns=all_features,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        transformed_feature_names=[],
        model_version=MODEL_VERSION,
    )
    log.info("Assembled bundle from component artifacts.")
    return bundle


def load_shap_summary() -> Optional[Dict[str, Any]]:
    return _load_json_safe(SHAP_SUMMARY_PATH)


def load_metrics() -> Optional[Dict[str, Any]]:
    return _load_json_safe(METRICS_PATH)


def _load_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        log.warning("Could not load %s: %s", path.name, exc)
        return None
