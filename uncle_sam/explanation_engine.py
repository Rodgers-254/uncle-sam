"""Generate human-readable explanations for insurance pricing decisions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from uncle_sam.settings import SHAP_SUMMARY_PATH

_WEATHER_FEATURES = frozenset({
    "temperature_c", "humidity_pct", "precipitation_mm",
    "wind_speed_mps", "cloud_cover_pct", "pressure_hpa",
    "drought_index", "flood_risk",
})

_RISK_CATEGORY_THRESHOLDS = {
    "Very High": 0.9,
    "High": 0.7,
    "Moderate": 0.5,
    "Low": 0.3,
}


def risk_category(loss_ratio: float) -> str:
    if loss_ratio >= 0.9:
        return "Very High"
    if loss_ratio >= 0.7:
        return "High"
    if loss_ratio >= 0.5:
        return "Moderate"
    if loss_ratio >= 0.3:
        return "Elevated"
    return "Low"


def build_explanation(
    *,
    frequency_prediction: float,
    severity_prediction: float,
    pure_premium: float,
    recommended_min_premium: float,
    contributions: List[Dict[str, Any]],
    fallback_used: bool,
) -> Dict[str, Any]:
    top_positive = [c for c in contributions if float(c.get("value", 0.0)) >= 0][:3]
    top_negative = [c for c in contributions if float(c.get("value", 0.0)) < 0][:3]
    weather_contribution = sum(
        float(c.get("value", 0.0))
        for c in contributions
        if str(c.get("feature")) in _WEATHER_FEATURES
    )

    summary = (
        f"Advisory pricing estimates an expected annual claim frequency of {frequency_prediction:.4f}, "
        f"expected severity per claim of {severity_prediction:,.2f}, "
        f"and a pure premium of {pure_premium:,.2f}. "
        f"The indicated minimum premium is {recommended_min_premium:,.2f}."
    )
    if fallback_used:
        summary += (
            " Note: trained model artifacts were unavailable; actuarial fallback rules were applied. "
            "Results are indicative only."
        )
    elif abs(weather_contribution) > 1e-9:
        summary += (
            f" Weather and climate features contributed {weather_contribution:+.3f} to the premium signal."
        )

    return {
        "summary": summary,
        "human_readable": summary,
        "top_positive_contributors": top_positive,
        "top_negative_contributors": top_negative,
        "weather_contribution": round(weather_contribution, 6),
        "fallback_used": fallback_used,
    }


def load_global_feature_importance() -> List[Dict[str, Any]]:
    """Load global feature importance from the SHAP summary JSON, if available."""
    if not SHAP_SUMMARY_PATH.exists():
        return []
    try:
        data = json.loads(SHAP_SUMMARY_PATH.read_text(encoding="utf-8"))
        return list(data.get("global_feature_importance", []))
    except Exception:
        return []
