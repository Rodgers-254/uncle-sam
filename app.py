"""
Uncle Sam — Insurance ML Demo
------------------------------
Interactive Streamlit app for insurance risk estimation and premium indication.

DISCLAIMER: Demo only. Not production insurance underwriting software.
Outputs require qualified human review. Not financial or insurance advice.
"""

from __future__ import annotations

import json
from typing import Any, Dict

import streamlit as st

from uncle_sam.artifact_loader import load_bundle, load_metrics, load_shap_summary
from uncle_sam.explanation_engine import load_global_feature_importance, risk_category
from uncle_sam.prediction_service import run_inference
from uncle_sam.scenario_library import SCENARIOS, get_scenario, list_scenario_labels
from uncle_sam.ui_helpers import (
    DISCLAIMER,
    RECOMMENDATION_LABELS,
    RISK_COLOR,
    TREND_COLOR,
    build_result_summary,
    format_currency,
    format_pct,
    render_feature_importance_table,
)

st.set_page_config(
    page_title="Uncle Sam — Insurance ML Demo",
    page_icon="🏛️",
    layout="wide",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("Uncle Sam")
    st.caption("Public Insurance ML Demo")
    st.warning(DISCLAIMER)
    st.markdown("---")
    st.markdown("**Model Status**")
    bundle = load_bundle()
    if bundle is not None:
        st.success(f"Bundle loaded: `{bundle.model_version}`")
    else:
        st.info("Bundle unavailable — actuarial fallback active.")
    st.markdown("---")
    metrics = load_metrics()
    if metrics:
        with st.expander("Model Metrics"):
            freq_m = metrics.get("frequency", {})
            sev_m = metrics.get("severity", {})
            prem_m = metrics.get("premium", {})
            st.markdown("**Frequency (Poisson)**")
            st.json({k: round(v, 4) for k, v in freq_m.items() if isinstance(v, float)})
            st.markdown("**Severity (Gamma)**")
            st.json({k: round(v, 4) for k, v in sev_m.items() if isinstance(v, float)})
            st.markdown("**Premium (Tweedie)**")
            st.json({k: round(v, 4) for k, v in prem_m.items() if isinstance(v, float)})


# ── Header ────────────────────────────────────────────────────────────────────

st.title("🏛️ Uncle Sam — Insurance ML Demo")
st.markdown(
    "Estimate claim frequency, severity, and premium using a trained GLM ensemble. "
    "Choose a scenario or enter custom values."
)
st.error(
    "⚠️ **Demo only.** Outputs are for illustrative purposes and are not production insurance "
    "underwriting decisions. Results require qualified human review."
)


# ── Scenario Selector ─────────────────────────────────────────────────────────

scenario_labels = list_scenario_labels()
scenario_keys = list(scenario_labels.keys())
scenario_display = [scenario_labels[k] for k in scenario_keys]

selected_idx = st.selectbox(
    "Select a scenario",
    range(len(scenario_keys)),
    format_func=lambda i: scenario_display[i],
    index=0,
)
selected_key = scenario_keys[selected_idx]

if selected_key != "custom":
    desc = SCENARIOS[selected_key]["description"]
    st.info(f"**{scenario_labels[selected_key]}**: {desc}")

base_inputs: Dict[str, Any] = get_scenario(selected_key)

# ── Input Form ────────────────────────────────────────────────────────────────

st.markdown("### Input Parameters")

with st.form("insurance_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Policy Details**")
        asset_value = st.number_input(
            "Asset Value",
            min_value=1.0,
            max_value=10_000_000.0,
            value=float(base_inputs.get("asset_value", 50000.0)),
            step=1000.0,
            help="Total insured value of the asset",
        )
        historical_claims = st.number_input(
            "Historical Claims (total)",
            min_value=0,
            max_value=100,
            value=int(base_inputs.get("historical_claims", 1)),
            step=1,
        )
        premium_charged = st.number_input(
            "Current Premium Charged",
            min_value=0.0,
            max_value=1_000_000.0,
            value=float(base_inputs.get("premium_charged", 2500.0)),
            step=100.0,
        )
        high_risk_zone = st.checkbox(
            "High-Risk Zone",
            value=bool(base_inputs.get("high_risk_zone", False)),
        )
        comprehensive_coverage = st.checkbox(
            "Comprehensive Coverage",
            value=bool(base_inputs.get("comprehensive_coverage", True)),
        )

    with col2:
        st.markdown("**Asset Classification**")
        region = st.selectbox(
            "Region",
            ["central", "coastal", "north", "south", "east", "west", "Unknown"],
            index=["central", "coastal", "north", "south", "east", "west", "Unknown"].index(
                base_inputs.get("region", "central")
            )
            if base_inputs.get("region", "central") in ["central", "coastal", "north", "south", "east", "west", "Unknown"]
            else 0,
        )
        corridor = st.selectbox(
            "Corridor",
            ["central_corridor", "coastal_corridor", "north_corridor", "general_corridor"],
            index=["central_corridor", "coastal_corridor", "north_corridor", "general_corridor"].index(
                base_inputs.get("corridor", "central_corridor")
            )
            if base_inputs.get("corridor") in ["central_corridor", "coastal_corridor", "north_corridor", "general_corridor"]
            else 0,
        )
        product_type = st.selectbox(
            "Product Type",
            ["cargo", "crop", "route_delay", "general_product"],
            index=["cargo", "crop", "route_delay", "general_product"].index(
                base_inputs.get("product_type", "cargo")
            )
            if base_inputs.get("product_type") in ["cargo", "crop", "route_delay", "general_product"]
            else 0,
        )
        asset_type = st.selectbox(
            "Asset Type",
            ["vehicle", "equipment", "land", "building", "general_asset"],
            index=["vehicle", "equipment", "land", "building", "general_asset"].index(
                base_inputs.get("asset_type", "vehicle")
            )
            if base_inputs.get("asset_type") in ["vehicle", "equipment", "land", "building", "general_asset"]
            else 0,
        )

    with col3:
        st.markdown("**Risk Scores**")
        route_risk_score = st.slider(
            "Route Risk Score",
            0.0, 1.0,
            float(base_inputs.get("route_risk_score", 0.25)),
            0.05,
        )
        corridor_risk_score = st.slider(
            "Corridor Risk Score",
            0.0, 1.0,
            float(base_inputs.get("corridor_risk_score", 0.25)),
            0.05,
        )
        telemetry_risk_score = st.slider(
            "Telemetry Risk Score",
            0.0, 1.0,
            float(base_inputs.get("telemetry_risk_score", 0.0)),
            0.05,
        )
        market_volatility_index = st.slider(
            "Market Volatility Index",
            0.0, 1.0,
            float(base_inputs.get("market_volatility_index", 0.0)),
            0.05,
        )
        claim_count_history_12m = st.number_input(
            "Claim Count (last 12 months)",
            min_value=0.0,
            max_value=50.0,
            value=float(base_inputs.get("claim_count_history_12m") or historical_claims),
            step=1.0,
        )
        claim_severity_history = st.number_input(
            "Historical Claim Severity",
            min_value=0.0,
            max_value=5_000_000.0,
            value=float(base_inputs.get("claim_severity_history") or asset_value * 0.05),
            step=500.0,
        )

    st.markdown("**Risk Factors** (actuarial multipliers)")
    rf_col1, rf_col2, rf_col3, rf_col4 = st.columns(4)
    default_rf = base_inputs.get("risk_factors") or {}
    with rf_col1:
        peril_factor = st.number_input("Peril Factor", 0.1, 4.0, float(default_rf.get("peril_factor", 1.0)), 0.1)
        region_factor = st.number_input("Region Factor", 0.1, 4.0, float(default_rf.get("region_factor", 1.0)), 0.1)
    with rf_col2:
        volatility_factor = st.number_input("Volatility Factor", 0.1, 4.0, float(default_rf.get("volatility_factor", 1.0)), 0.1)
        base_damage_ratio = st.number_input("Base Damage Ratio", 0.01, 0.9, float(default_rf.get("base_damage_ratio", 0.08)), 0.01)
    with rf_col3:
        expense_loading = st.number_input("Expense Loading", 0.01, 1.5, float(default_rf.get("expense_loading", 0.18)), 0.01)
        profit_margin = st.number_input("Profit Margin", 0.0, 0.8, float(default_rf.get("profit_margin", 0.08)), 0.01)
    with rf_col4:
        catastrophe_buffer = st.number_input("Catastrophe Buffer", 0.0, 0.8, float(default_rf.get("catastrophe_buffer", 0.06)), 0.01)
        inflation_factor = st.number_input("Inflation Factor", 0.5, 3.0, float(default_rf.get("inflation_factor", 1.0)), 0.05)

    submitted = st.form_submit_button("Run Prediction", type="primary", use_container_width=True)


# ── Run Prediction ────────────────────────────────────────────────────────────

if submitted:
    payload: Dict[str, Any] = {
        "asset_value": asset_value,
        "historical_claims": historical_claims,
        "premium_charged": premium_charged,
        "high_risk_zone": high_risk_zone,
        "comprehensive_coverage": comprehensive_coverage,
        "region": region,
        "corridor": corridor,
        "product_type": product_type,
        "asset_type": asset_type,
        "route_risk_score": route_risk_score,
        "corridor_risk_score": corridor_risk_score,
        "telemetry_risk_score": telemetry_risk_score,
        "market_volatility_index": market_volatility_index,
        "claim_count_history_12m": claim_count_history_12m,
        "claim_severity_history": claim_severity_history,
        "risk_factors": {
            "peril_factor": peril_factor,
            "region_factor": region_factor,
            "volatility_factor": volatility_factor,
            "base_damage_ratio": base_damage_ratio,
            "expense_loading": expense_loading,
            "profit_margin": profit_margin,
            "catastrophe_buffer": catastrophe_buffer,
            "inflation_factor": inflation_factor,
        },
    }

    with st.spinner("Running inference..."):
        try:
            result = run_inference(payload)
        except Exception as exc:
            st.error(f"Inference error: {exc}")
            st.stop()

    # ── Results ───────────────────────────────────────────────────────────────

    st.markdown("---")
    st.markdown("## Results")

    if result.get("fallback_used"):
        st.warning(
            "Actuarial fallback mode: trained model artifacts were not available. "
            "Results are rule-based estimates."
        )
    if result.get("warnings"):
        with st.expander("Inference warnings"):
            for w in result["warnings"]:
                st.text(w)

    loss_ratio = result.get("loss_ratio_projection", 0.0)
    cat = risk_category(loss_ratio)
    cat_color = RISK_COLOR.get(cat, "#888888")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Claim Frequency / Year", f"{result.get('expected_annual_frequency', 0.0):.4f}")
    m2.metric("Avg Claim Severity", format_currency(result.get("expected_severity_per_claim", 0.0)))
    m3.metric("Pure Premium", format_currency(result.get("pure_premium", 0.0)))
    m4.metric("Recommended Min Premium", format_currency(result.get("recommended_min_premium", 0.0)))

    rc1, rc2, rc3 = st.columns(3)
    rc1.metric("Loss Ratio Projection", format_pct(loss_ratio))
    rc2.metric("Risk Trend", result.get("risk_trend", "STABLE").replace("_", " ").title())
    rc3.metric(
        "Recommendation",
        RECOMMENDATION_LABELS.get(result.get("recommendation", ""), result.get("recommendation", "")),
    )

    st.markdown(
        f"**Risk Category:** <span style='background:{cat_color};color:white;"
        f"padding:2px 12px;border-radius:4px;font-weight:bold'>{cat}</span>",
        unsafe_allow_html=True,
    )

    # ── Explanation ───────────────────────────────────────────────────────────

    st.markdown("---")
    st.markdown("### Explanation")
    explanation = result.get("explanation", {})
    st.info(explanation.get("human_readable", "No explanation available."))

    pricing_col1, pricing_col2 = st.columns(2)
    with pricing_col1:
        st.markdown("**Pricing Guidance**")
        guidance = result.get("pricing_guidance", {})
        st.json({
            "Expense Loading": format_pct(guidance.get("expense_loading", 0.0)),
            "Profit Margin": format_pct(guidance.get("profit_margin", 0.0)),
            "Catastrophe Buffer": format_pct(guidance.get("catastrophe_buffer", 0.0)),
        })
    with pricing_col2:
        st.markdown("**Model Components**")
        st.json({
            "Frequency Model": result.get("frequency_model", {}).get("model_type", "N/A"),
            "Severity Model": result.get("severity_model", {}).get("model_type", "N/A"),
            "Premium Model": result.get("premium_model", {}).get("model_type", "N/A"),
            "Model Version": result.get("model_version", "N/A"),
        })

    # ── Feature Drivers ───────────────────────────────────────────────────────

    contribs = result.get("contributing_features", [])
    global_importance = load_global_feature_importance()

    if contribs or global_importance:
        st.markdown("---")
        st.markdown("### Feature Drivers")
        tab1, tab2 = st.tabs(["Instance Contributions", "Global Feature Importance"])

        with tab1:
            if contribs:
                import pandas as pd
                df = pd.DataFrame(contribs)
                df = df.rename(columns={"feature": "Feature", "value": "Contribution"})
                df["Contribution"] = df["Contribution"].round(4)
                st.dataframe(df, use_container_width=True)
            else:
                st.info("Instance-level contributions not available for fallback mode.")

        with tab2:
            if global_importance:
                import pandas as pd
                rows = render_feature_importance_table(global_importance)
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
            else:
                st.info("Global SHAP summary not available.")

    # ── Raw Output ────────────────────────────────────────────────────────────

    with st.expander("Raw Inference Output (JSON)"):
        st.json(result)

    # ── Warnings ──────────────────────────────────────────────────────────────

    st.markdown("---")
    st.caption(
        "This demo uses legacy GLM artifacts trained on synthetic data. "
        "Outputs are advisory only and do not constitute insurance underwriting decisions. "
        "No real customer data is processed. Human review required before any binding action."
    )
