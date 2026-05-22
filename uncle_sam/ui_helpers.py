"""Streamlit UI helper utilities for Uncle Sam."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


DISCLAIMER = (
    "**DEMO ONLY** — This tool is not production insurance underwriting software. "
    "Outputs are illustrative and require qualified human review before any binding action. "
    "This is not financial or insurance advice."
)

RISK_COLOR = {
    "Very High": "#d62728",
    "High": "#ff7f0e",
    "Moderate": "#bcbd22",
    "Elevated": "#17becf",
    "Low": "#2ca02c",
}

TREND_COLOR = {
    "HARDENING_REQUIRED": "#d62728",
    "STABLE": "#2ca02c",
    "EXPANSION_OPPORTUNITY": "#1f77b4",
}

RECOMMENDATION_LABELS: Dict[str, str] = {
    "REPRICE_UP": "Reprice Upward",
    "INCREASE_PREMIUM_OR_RESTRICT_COVERAGE": "Increase Premium or Restrict Coverage",
    "ACCEPTABLE": "Acceptable",
    "COMPETITIVE_PRICING_OK": "Competitive Pricing OK",
}


def format_currency(value: float) -> str:
    return f"{value:,.2f}"


def format_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def risk_badge(category: str) -> str:
    color = RISK_COLOR.get(category, "#888888")
    return f'<span style="background:{color};color:white;padding:2px 10px;border-radius:4px;font-weight:bold">{category}</span>'


def trend_badge(trend: str) -> str:
    color = TREND_COLOR.get(trend, "#888888")
    label = trend.replace("_", " ").title()
    return f'<span style="background:{color};color:white;padding:2px 10px;border-radius:4px;font-weight:bold">{label}</span>'


def render_feature_importance_table(importance_list: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Return a list of dicts suitable for st.dataframe display."""
    rows = []
    for item in importance_list:
        feature = str(item.get("feature", ""))
        importance = float(item.get("importance", 0.0))
        bar = "█" * int(importance * 20)
        rows.append({"Feature": feature, "Importance": f"{importance:.4f}", "Signal": bar})
    return rows


def build_result_summary(result: Dict[str, Any]) -> Dict[str, str]:
    """Extract key display values from inference result."""
    from uncle_sam.explanation_engine import risk_category
    loss_ratio = result.get("loss_ratio_projection", 0.0)
    return {
        "Claim Frequency": f"{result.get('expected_annual_frequency', 0.0):.4f} claims/year",
        "Claim Severity": format_currency(result.get("expected_severity_per_claim", 0.0)),
        "Pure Premium": format_currency(result.get("pure_premium", 0.0)),
        "Recommended Min Premium": format_currency(result.get("recommended_min_premium", 0.0)),
        "Loss Ratio Projection": format_pct(loss_ratio),
        "Risk Category": risk_category(loss_ratio),
        "Risk Trend": result.get("risk_trend", "STABLE"),
        "Recommendation": RECOMMENDATION_LABELS.get(
            result.get("recommendation", ""), result.get("recommendation", "")
        ),
        "Model Version": result.get("model_version", "unknown"),
        "Fallback Used": "Yes" if result.get("fallback_used") else "No",
    }
