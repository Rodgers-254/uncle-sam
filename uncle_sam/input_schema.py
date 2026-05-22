"""Input schema and validation for insurance inference requests."""

from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field, field_validator


NUMERIC_FEATURES = (
    "asset_value",
    "historical_claims",
    "premium_charged",
    "high_risk_zone_flag",
    "comprehensive_coverage_flag",
    "peril_factor",
    "region_factor",
    "volatility_factor",
    "base_damage_ratio",
    "severity_shape",
    "inflation_factor",
    "expense_loading",
    "profit_margin",
    "catastrophe_buffer",
    "delay_mean_hours",
    "delay_frequency_30d",
    "route_risk_score",
    "corridor_risk_score",
    "claim_count_history_12m",
    "claim_severity_history",
    "telemetry_risk_score",
    "market_volatility_index",
    "temperature_c",
    "humidity_pct",
    "precipitation_mm",
    "wind_speed_mps",
    "cloud_cover_pct",
    "pressure_hpa",
    "drought_index",
    "flood_risk",
    "weather_missing",
    "asset_log_value",
    "claims_frequency_proxy",
)

CATEGORICAL_FEATURES = ("region", "corridor", "product_type", "asset_type")

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_DEFAULTS: Dict[str, Any] = {
    "asset_value": 50000.0,
    "historical_claims": 1,
    "premium_charged": 2500.0,
    "high_risk_zone_flag": 0.0,
    "comprehensive_coverage_flag": 1.0,
    "peril_factor": 1.0,
    "region_factor": 1.0,
    "volatility_factor": 1.0,
    "base_damage_ratio": 0.08,
    "severity_shape": 2.2,
    "inflation_factor": 1.0,
    "expense_loading": 0.18,
    "profit_margin": 0.08,
    "catastrophe_buffer": 0.06,
    "delay_mean_hours": 0.0,
    "delay_frequency_30d": 0.0,
    "route_risk_score": 0.25,
    "corridor_risk_score": 0.25,
    "claim_count_history_12m": 1.0,
    "claim_severity_history": 2500.0,
    "telemetry_risk_score": 0.0,
    "market_volatility_index": 0.0,
    "temperature_c": 25.0,
    "humidity_pct": 60.0,
    "precipitation_mm": 50.0,
    "wind_speed_mps": 5.0,
    "cloud_cover_pct": 40.0,
    "pressure_hpa": 1013.0,
    "drought_index": 0.25,
    "flood_risk": 0.25,
    "region": "central",
    "corridor": "central_corridor",
    "product_type": "cargo",
    "asset_type": "vehicle",
}


class RiskFactors(BaseModel):
    peril_factor: float = Field(1.0, ge=0.1, le=4.0)
    region_factor: float = Field(1.0, ge=0.1, le=4.0)
    volatility_factor: float = Field(1.0, ge=0.1, le=4.0)
    base_damage_ratio: float = Field(0.08, ge=0.01, le=0.9)
    severity_shape: float = Field(2.2, ge=0.5, le=8.0)
    inflation_factor: float = Field(1.0, ge=0.5, le=3.0)
    expense_loading: float = Field(0.18, ge=0.01, le=1.5)
    profit_margin: float = Field(0.08, ge=0.0, le=0.8)
    catastrophe_buffer: float = Field(0.06, ge=0.0, le=0.8)
    frequency_dispersion: float = Field(0.0, ge=0.0, le=5.0)


class InsuranceInput(BaseModel):
    asset_value: float = Field(50000.0, gt=0.0, description="Insured asset value")
    historical_claims: int = Field(1, ge=0, description="Total historical claims")
    premium_charged: float = Field(2500.0, ge=0.0, description="Current premium charged")
    high_risk_zone: bool = Field(False, description="Asset located in high-risk zone")
    comprehensive_coverage: bool = Field(True, description="Comprehensive coverage in force")
    region: str = Field("central", description="Geographic region")
    corridor: str = Field("central_corridor", description="Logistics corridor")
    product_type: str = Field("cargo", description="Insurance product type")
    asset_type: str = Field("vehicle", description="Asset category")
    route_risk_score: float = Field(0.25, ge=0.0, le=1.0)
    corridor_risk_score: float = Field(0.25, ge=0.0, le=1.0)
    claim_count_history_12m: Optional[float] = Field(None, ge=0.0)
    claim_severity_history: Optional[float] = Field(None, ge=0.0)
    telemetry_risk_score: float = Field(0.0, ge=0.0, le=1.0)
    market_volatility_index: float = Field(0.0, ge=0.0, le=1.0)
    delay_mean_hours: float = Field(0.0, ge=0.0)
    delay_frequency_30d: float = Field(0.0, ge=0.0)
    weather_latitude: Optional[float] = Field(None)
    weather_longitude: Optional[float] = Field(None)
    risk_factors: Optional[RiskFactors] = None

    @field_validator("region", "corridor", "product_type", "asset_type", mode="before")
    @classmethod
    def coerce_str(cls, v: Any) -> str:
        return str(v) if v is not None else "unknown"
