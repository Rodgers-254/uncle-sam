"""Feature engineering: builds a normalized DataFrame from raw insurance inputs."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from uncle_sam.input_schema import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
)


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


def build_feature_frame(
    payload: Mapping[str, Any],
    *,
    weather_snapshot: Optional[Mapping[str, Any]] = None,
    climate_snapshot: Optional[Mapping[str, Any]] = None,
) -> pd.DataFrame:
    """Convert a raw input payload into the normalized feature DataFrame expected by the models."""
    risk_factors = dict(payload.get("risk_factors") or {})
    weather = dict(weather_snapshot or {})
    climate = dict(climate_snapshot or {})

    asset_value = max(1.0, _safe_float(payload.get("asset_value"), 1.0))
    historical_claims = max(0, _safe_int(payload.get("historical_claims"), 0))

    values: dict[str, Any] = {
        "asset_value": asset_value,
        "historical_claims": float(historical_claims),
        "premium_charged": max(0.0, _safe_float(payload.get("premium_charged"), 0.0)),
        "high_risk_zone_flag": float(1.0 if bool(payload.get("high_risk_zone")) else 0.0),
        "comprehensive_coverage_flag": float(1.0 if bool(payload.get("comprehensive_coverage")) else 0.0),
        "peril_factor": _safe_float(risk_factors.get("peril_factor"), 1.0),
        "region_factor": _safe_float(risk_factors.get("region_factor"), 1.0),
        "volatility_factor": _safe_float(risk_factors.get("volatility_factor"), 1.0),
        "base_damage_ratio": _safe_float(risk_factors.get("base_damage_ratio"), 0.08),
        "severity_shape": _safe_float(risk_factors.get("severity_shape"), 2.2),
        "inflation_factor": _safe_float(risk_factors.get("inflation_factor"), 1.0),
        "expense_loading": _safe_float(risk_factors.get("expense_loading"), 0.18),
        "profit_margin": _safe_float(risk_factors.get("profit_margin"), 0.08),
        "catastrophe_buffer": _safe_float(risk_factors.get("catastrophe_buffer"), 0.06),
        "delay_mean_hours": _safe_float(
            payload.get("delay_mean_hours") or risk_factors.get("delay_mean_hours"), 0.0
        ),
        "delay_frequency_30d": _safe_float(
            payload.get("delay_frequency_30d") or risk_factors.get("delay_frequency_30d"), 0.0
        ),
        "route_risk_score": _safe_float(
            payload.get("route_risk_score") or risk_factors.get("route_risk_score"), 0.25
        ),
        "corridor_risk_score": _safe_float(
            payload.get("corridor_risk_score") or risk_factors.get("corridor_risk_score"), 0.25
        ),
        "claim_count_history_12m": _safe_float(
            payload.get("claim_count_history_12m"), historical_claims
        ),
        "claim_severity_history": _safe_float(
            payload.get("claim_severity_history"), asset_value * 0.05
        ),
        "telemetry_risk_score": _safe_float(
            payload.get("telemetry_risk_score") or risk_factors.get("telemetry_risk_score"), 0.0
        ),
        "market_volatility_index": _safe_float(
            payload.get("market_volatility_index") or risk_factors.get("market_volatility_index"), 0.0
        ),
        "temperature_c": _safe_float(weather.get("temperature_c"), np.nan),
        "humidity_pct": _safe_float(weather.get("humidity_pct"), np.nan),
        "precipitation_mm": _safe_float(weather.get("precipitation_mm"), np.nan),
        "wind_speed_mps": _safe_float(weather.get("wind_speed_mps"), np.nan),
        "cloud_cover_pct": _safe_float(weather.get("cloud_cover_pct"), np.nan),
        "pressure_hpa": _safe_float(weather.get("pressure_hpa"), np.nan),
        "drought_index": _safe_float(climate.get("drought_index"), 0.25),
        "flood_risk": _safe_float(climate.get("flood_risk"), 0.25),
        "weather_missing": float(0.0 if weather else 1.0),
        "asset_log_value": float(np.log1p(asset_value)),
        "claims_frequency_proxy": float(historical_claims / 12.0),
        "region": str(payload.get("region") or risk_factors.get("region") or "Unknown"),
        "corridor": str(payload.get("corridor") or risk_factors.get("corridor") or "general_corridor"),
        "product_type": str(payload.get("product_type") or risk_factors.get("product_type") or "general_product"),
        "asset_type": str(payload.get("asset_type") or risk_factors.get("asset_type") or "general_asset"),
    }

    frame = pd.DataFrame([values], columns=list(ALL_FEATURES))
    for col in NUMERIC_FEATURES:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        frame[col] = frame[col].fillna("unknown").astype(str)
    return frame
