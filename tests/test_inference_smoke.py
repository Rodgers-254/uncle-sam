from __future__ import annotations

from uncle_sam.prediction_service import run_inference
from uncle_sam.scenario_library import get_scenario


def test_run_inference_smoke_low_risk():
    features = get_scenario("low_risk")
    out = run_inference(features)
    assert isinstance(out, dict)
    for k in (
        "expected_annual_frequency",
        "expected_severity_per_claim",
        "pure_premium",
        "recommended_min_premium",
        "loss_ratio_projection",
        "risk_trend",
        "recommendation",
        "fallback_used",
        "advisory_only",
    ):
        assert k in out
    assert out["expected_annual_frequency"] >= 0.0
    assert out["expected_severity_per_claim"] >= 0.0
    assert out["pure_premium"] >= 0.0
    assert out["recommended_min_premium"] >= 0.0
    assert out["advisory_only"] is True


def test_run_inference_smoke_high_severity():
    features = get_scenario("high_severity")
    out = run_inference(features)
    assert out["expected_severity_per_claim"] >= 0.0

