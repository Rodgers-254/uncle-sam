"""Run insurance inference against loaded artifacts with fallback pricing."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Dict, Sequence

import numpy as np
from scipy.stats import gamma as gamma_dist
from scipy.stats import nbinom, poisson

from uncle_sam.artifact_loader import InsuranceBundle, load_bundle
from uncle_sam.explanation_engine import build_explanation
from uncle_sam.feature_builder import build_feature_frame
from uncle_sam.settings import MODEL_VERSION

log = logging.getLogger(__name__)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return int(default)


def _clamp(value: float, lo: float = 0.1, hi: float = 4.0) -> float:
    return float(max(lo, min(hi, value)))


def _trend(loss_ratio: float) -> str:
    if loss_ratio >= 0.9:
        return "HARDENING_REQUIRED"
    if loss_ratio <= 0.45:
        return "EXPANSION_OPPORTUNITY"
    return "STABLE"


def _recommendation(loss_ratio: float) -> str:
    if loss_ratio >= 1.0:
        return "REPRICE_UP"
    if _trend(loss_ratio) == "HARDENING_REQUIRED":
        return "INCREASE_PREMIUM_OR_RESTRICT_COVERAGE"
    if _trend(loss_ratio) == "EXPANSION_OPPORTUNITY":
        return "COMPETITIVE_PRICING_OK"
    return "ACCEPTABLE"


def _to_dense_float32(matrix: Any) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def _run_bundle(bundle: InsuranceBundle, feature_frame: Any) -> Dict[str, Any]:
    from uncle_sam.input_schema import ALL_FEATURES
    cols = bundle.feature_columns if bundle.feature_columns else list(ALL_FEATURES)
    available = [c for c in cols if c in feature_frame.columns]
    ordered = feature_frame.loc[:, available].copy()
    transformed = _to_dense_float32(bundle.preprocessor.transform(ordered))

    freq = max(0.0, float(bundle.frequency_model.predict(transformed)[0]))
    sev = max(0.0, float(bundle.severity_model.predict(transformed)[0]))
    prem = max(0.0, float(bundle.premium_model.predict(transformed)[0]))

    contributions: list[Dict[str, Any]] = []
    if bundle.transformed_feature_names and hasattr(bundle.premium_model, "coef_"):
        coefs = np.asarray(bundle.premium_model.coef_).flatten()
        vec = transformed[0]
        n = min(len(coefs), len(vec), len(bundle.transformed_feature_names))
        raw_contribs = [(bundle.transformed_feature_names[i], float(coefs[i] * vec[i])) for i in range(n)]
        raw_contribs.sort(key=lambda x: abs(x[1]), reverse=True)
        contributions = [{"feature": name, "value": val} for name, val in raw_contribs[:10]]

    return {
        "expected_annual_frequency": freq,
        "expected_severity_per_claim": sev,
        "pure_premium": prem,
        "contributions": contributions,
        "model_type": "bundle",
    }


def _fallback_frequency(features: Dict[str, Any]) -> Dict[str, Any]:
    risk_factors = dict(features.get("risk_factors") or {})
    historical_claims = max(0, _safe_int(features.get("historical_claims"), 0))
    peril_factor = _clamp(_safe_float(risk_factors.get("peril_factor"), 1.0))
    region_factor = _clamp(_safe_float(risk_factors.get("region_factor"), 1.0))
    flood_risk = _safe_float(features.get("flood_risk") or risk_factors.get("flood_risk"), 0.25)
    drought_index = _safe_float(features.get("drought_index") or risk_factors.get("drought_index"), 0.25)
    climate_factor = 1.0 + 0.6 * flood_risk + 0.5 * drought_index
    claims_history_factor = 1.0 + min(historical_claims, 12) * 0.10
    volatility_factor = _clamp(_safe_float(risk_factors.get("volatility_factor"), 1.0))

    expected_lambda = max(
        0.005,
        0.06 * peril_factor * region_factor * climate_factor * claims_history_factor * volatility_factor,
    )
    dispersion = max(0.0, _safe_float(risk_factors.get("frequency_dispersion"), 0.0))
    if dispersion > 0.25:
        r = max(1.0, 1.0 / dispersion)
        p = r / (r + expected_lambda)
        expected_frequency = float(nbinom.mean(r, p))
        model_type = "negative_binomial_fallback"
    else:
        expected_frequency = float(poisson.mean(expected_lambda))
        model_type = "poisson_fallback"

    return {
        "model_type": model_type,
        "expected_annual_frequency": round(expected_frequency, 6),
        "lambda": round(expected_lambda, 6),
    }


def _fallback_severity(features: Dict[str, Any]) -> Dict[str, Any]:
    risk_factors = dict(features.get("risk_factors") or {})
    asset_value = max(1.0, _safe_float(features.get("asset_value"), 1.0))
    base_damage_ratio = _clamp(_safe_float(risk_factors.get("base_damage_ratio"), 0.08), 0.01, 0.9)
    coverage_factor = 1.2 if bool(features.get("comprehensive_coverage")) else 1.0
    flood_risk = _safe_float(features.get("flood_risk") or risk_factors.get("flood_risk"), 0.25)
    climate_factor = 1.0 + 0.7 * flood_risk
    inflation_factor = _clamp(_safe_float(risk_factors.get("inflation_factor"), 1.0), 0.5, 3.0)
    severity_mean = max(1.0, asset_value * base_damage_ratio * coverage_factor * climate_factor * inflation_factor)
    shape = _clamp(_safe_float(risk_factors.get("severity_shape"), 2.2), 0.5, 8.0)
    scale = severity_mean / shape
    expected_severity = float(gamma_dist.mean(shape, scale=scale))
    return {
        "model_type": "gamma_fallback",
        "expected_severity_per_claim": round(expected_severity, 6),
    }


def run_inference(features: Dict[str, Any]) -> Dict[str, Any]:
    """Run full insurance inference pipeline and return a structured result dict."""
    started = time.perf_counter()
    artifact_id = f"ins_{uuid.uuid4().hex[:12]}"
    warnings: list[str] = []

    feature_frame = build_feature_frame(features)
    bundle = None
    fallback_used = False
    contributions: Sequence[Dict[str, Any]] = []

    try:
        bundle = load_bundle()
    except Exception as exc:
        warnings.append(f"bundle_load_error:{exc}")

    if bundle is not None:
        try:
            result = _run_bundle(bundle, feature_frame)
            frequency_prediction = float(result["expected_annual_frequency"])
            severity_prediction = float(result["expected_severity_per_claim"])
            pure_premium = float(result["pure_premium"])
            contributions = result["contributions"]
            model_version = bundle.model_version
            frequency_meta = {"model_type": "PoissonRegressor", "expected_annual_frequency": round(frequency_prediction, 6)}
            severity_meta = {"model_type": "GammaRegressor", "expected_severity_per_claim": round(severity_prediction, 6)}
            premium_meta = {"model_type": "TweedieRegressor", "pure_premium": round(pure_premium, 6)}
        except Exception as exc:
            warnings.append(f"bundle_inference_error:{exc}")
            bundle = None

    if bundle is None:
        fallback_used = True
        freq_meta = _fallback_frequency(features)
        sev_meta = _fallback_severity(features)
        frequency_prediction = float(freq_meta["expected_annual_frequency"])
        severity_prediction = float(sev_meta["expected_severity_per_claim"])
        pure_premium = frequency_prediction * severity_prediction
        model_version = MODEL_VERSION
        frequency_meta = freq_meta
        severity_meta = sev_meta
        premium_meta = {"model_type": "pure_premium_fallback", "pure_premium": round(pure_premium, 6)}

    row = feature_frame.iloc[0]
    expense_loading = float(max(0.01, min(1.5, row.get("expense_loading", 0.18))))
    profit_margin = float(max(0.0, min(0.8, row.get("profit_margin", 0.08))))
    catastrophe_buffer = float(max(0.0, min(0.8, row.get("catastrophe_buffer", 0.06))))
    recommended_min_premium = pure_premium * (1.0 + expense_loading + profit_margin + catastrophe_buffer)

    premium_charged = max(1.0, _safe_float(features.get("premium_charged"), 1.0))
    loss_ratio = pure_premium / premium_charged

    explanation = build_explanation(
        frequency_prediction=frequency_prediction,
        severity_prediction=severity_prediction,
        pure_premium=pure_premium,
        recommended_min_premium=recommended_min_premium,
        contributions=list(contributions),
        fallback_used=fallback_used,
    )

    return {
        "artifact_id": artifact_id,
        "model_version": model_version,
        "expected_annual_frequency": round(frequency_prediction, 6),
        "expected_severity_per_claim": round(severity_prediction, 6),
        "pure_premium": round(pure_premium, 6),
        "recommended_min_premium": round(recommended_min_premium, 6),
        "loss_ratio_projection": round(loss_ratio, 6),
        "risk_trend": _trend(loss_ratio),
        "recommendation": _recommendation(loss_ratio),
        "pricing_guidance": {
            "expense_loading": round(expense_loading, 4),
            "profit_margin": round(profit_margin, 4),
            "catastrophe_buffer": round(catastrophe_buffer, 4),
        },
        "frequency_model": frequency_meta,
        "severity_model": severity_meta,
        "premium_model": premium_meta,
        "explanation": explanation,
        "contributing_features": list(contributions),
        "fallback_used": fallback_used,
        "advisory_only": True,
        "warnings": warnings,
        "latency_ms": int(round((time.perf_counter() - started) * 1000.0)),
    }
