# Insurance Pricing Model Card

## Summary

This model card describes the legacy GLM ensemble used in the Uncle Sam insurance ML demo.

- **Frequency model**: PoissonRegressor — estimates expected annual claim count
- **Severity model**: GammaRegressor — estimates expected loss per claim
- **Premium model**: TweedieRegressor — estimates pure premium directly

All outputs are advisory and do not authorize claims, payouts, or underwriting decisions.

## Intended Use

- Educational demonstration of actuarial GLM modelling patterns
- Exploration of insurance risk estimation using open-source ML libraries
- Reference implementation for model-serving, explanation, and Streamlit UI patterns

## Non-Intended Use

- Production insurance underwriting or pricing
- Regulatory compliance or actuarial certification
- Binding decisions without qualified human review
- Processing real customer or policyholder data

## Training Data

| Property | Value |
|---|---|
| Source type | Synthetic (not real insurance data) |
| Row count | 4,000 synthetic rows |
| Features | 37 (33 numeric + 4 categorical) |
| Training seed | 42 |

## Model Metrics

**Frequency (Poisson)**
- Mean Poisson Deviance: 1.0861
- MAE: 0.7175
- RMSE: 0.9364

**Severity (Gamma)**
- Mean Gamma Deviance: 0.2810
- MAE: 3,722.62
- RMSE: 39,218.94

**Premium (Tweedie)**
- Mean Tweedie Deviance: 115.69
- MAE: 3,007.25
- RMSE: 6,731.18

## Key Feature Drivers (Global Importance)

1. `asset_log_value` (0.561) — log-transformed asset value
2. `precipitation_mm` (0.198) — rainfall exposure
3. `route_risk_score` (0.195) — logistics route risk
4. `flood_risk` (0.136) — climate-based flood exposure
5. `corridor_risk_score` (0.118) — corridor-level risk

## Limitations

- **Synthetic data only**: Models were trained on artificially generated data. Performance on real insurance portfolios is unknown.
- **No negative binomial**: Over-dispersion is documented but the primary frequency model remains Poisson.
- **No regulatory validation**: These models have not been validated for any actuarial or regulatory purpose.
- **Legacy artifacts**: These are fixed legacy artifacts; retraining on real data is required for production use.
- **No protected class analysis**: Fairness analysis across protected characteristics has not been conducted.

## Fairness Limitations

No fairness or disparate impact analysis has been performed. The model should not be used in any context where fair treatment of individuals is a legal or ethical requirement without appropriate auditing.

## Human Review Requirement

All outputs from this model require qualified human review before any underwriting, pricing, or coverage decision is made.
