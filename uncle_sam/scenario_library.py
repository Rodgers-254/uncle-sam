"""Pre-built insurance scenarios for the demo app."""

from __future__ import annotations

from typing import Any, Dict

SCENARIOS: Dict[str, Dict[str, Any]] = {
    "low_risk": {
        "label": "Low-Risk Policyholder",
        "description": "A well-maintained asset in a stable region with a clean claims history.",
        "inputs": {
            "asset_value": 30000.0,
            "historical_claims": 0,
            "premium_charged": 1200.0,
            "high_risk_zone": False,
            "comprehensive_coverage": True,
            "region": "coastal",
            "corridor": "coastal_corridor",
            "product_type": "cargo",
            "asset_type": "vehicle",
            "route_risk_score": 0.10,
            "corridor_risk_score": 0.10,
            "claim_count_history_12m": 0.0,
            "claim_severity_history": 500.0,
            "telemetry_risk_score": 0.05,
            "market_volatility_index": 0.10,
            "delay_mean_hours": 2.0,
            "delay_frequency_30d": 1.0,
            "risk_factors": {
                "peril_factor": 0.7,
                "region_factor": 0.8,
                "volatility_factor": 0.7,
                "base_damage_ratio": 0.04,
                "severity_shape": 2.5,
                "inflation_factor": 1.0,
                "expense_loading": 0.18,
                "profit_margin": 0.08,
                "catastrophe_buffer": 0.04,
                "frequency_dispersion": 0.0,
            },
        },
    },
    "high_frequency": {
        "label": "High Claim-Frequency Profile",
        "description": "An asset with repeated historical claims across multiple incidents.",
        "inputs": {
            "asset_value": 55000.0,
            "historical_claims": 8,
            "premium_charged": 4500.0,
            "high_risk_zone": True,
            "comprehensive_coverage": True,
            "region": "north",
            "corridor": "north_corridor",
            "product_type": "route_delay",
            "asset_type": "vehicle",
            "route_risk_score": 0.70,
            "corridor_risk_score": 0.65,
            "claim_count_history_12m": 8.0,
            "claim_severity_history": 3500.0,
            "telemetry_risk_score": 0.60,
            "market_volatility_index": 0.40,
            "delay_mean_hours": 12.0,
            "delay_frequency_30d": 6.0,
            "risk_factors": {
                "peril_factor": 1.8,
                "region_factor": 1.6,
                "volatility_factor": 1.5,
                "base_damage_ratio": 0.12,
                "severity_shape": 2.0,
                "inflation_factor": 1.1,
                "expense_loading": 0.22,
                "profit_margin": 0.10,
                "catastrophe_buffer": 0.08,
                "frequency_dispersion": 0.5,
            },
        },
    },
    "high_severity": {
        "label": "High-Severity Claim Profile",
        "description": "An asset with lower claim frequency but very large individual losses.",
        "inputs": {
            "asset_value": 250000.0,
            "historical_claims": 2,
            "premium_charged": 9000.0,
            "high_risk_zone": False,
            "comprehensive_coverage": True,
            "region": "central",
            "corridor": "central_corridor",
            "product_type": "cargo",
            "asset_type": "equipment",
            "route_risk_score": 0.35,
            "corridor_risk_score": 0.30,
            "claim_count_history_12m": 2.0,
            "claim_severity_history": 85000.0,
            "telemetry_risk_score": 0.20,
            "market_volatility_index": 0.25,
            "delay_mean_hours": 6.0,
            "delay_frequency_30d": 2.0,
            "risk_factors": {
                "peril_factor": 1.2,
                "region_factor": 1.1,
                "volatility_factor": 1.3,
                "base_damage_ratio": 0.20,
                "severity_shape": 1.5,
                "inflation_factor": 1.05,
                "expense_loading": 0.20,
                "profit_margin": 0.10,
                "catastrophe_buffer": 0.10,
                "frequency_dispersion": 0.1,
            },
        },
    },
    "high_premium": {
        "label": "High-Premium Profile",
        "description": "A high-value asset requiring elevated premium across all risk dimensions.",
        "inputs": {
            "asset_value": 500000.0,
            "historical_claims": 5,
            "premium_charged": 25000.0,
            "high_risk_zone": True,
            "comprehensive_coverage": True,
            "region": "north",
            "corridor": "north_corridor",
            "product_type": "crop",
            "asset_type": "land",
            "route_risk_score": 0.80,
            "corridor_risk_score": 0.75,
            "claim_count_history_12m": 5.0,
            "claim_severity_history": 95000.0,
            "telemetry_risk_score": 0.70,
            "market_volatility_index": 0.65,
            "delay_mean_hours": 20.0,
            "delay_frequency_30d": 10.0,
            "risk_factors": {
                "peril_factor": 2.5,
                "region_factor": 2.2,
                "volatility_factor": 2.0,
                "base_damage_ratio": 0.30,
                "severity_shape": 1.8,
                "inflation_factor": 1.15,
                "expense_loading": 0.25,
                "profit_margin": 0.12,
                "catastrophe_buffer": 0.12,
                "frequency_dispersion": 0.8,
            },
        },
    },
}


def get_scenario(name: str) -> Dict[str, Any]:
    """Return scenario inputs by key, or empty dict for custom."""
    return SCENARIOS.get(name, {}).get("inputs", {})


def list_scenario_labels() -> Dict[str, str]:
    """Return {key: label} for UI display plus a custom option."""
    labels = {k: v["label"] for k, v in SCENARIOS.items()}
    labels["custom"] = "Custom Input"
    return labels
