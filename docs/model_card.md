# Model Card — Insurance GLM Demo

## Model Purpose

A three-model GLM ensemble for illustrative insurance risk estimation:

| Component | Algorithm | Target |
|---|---|---|
| Frequency | PoissonRegressor | Expected annual claim count |
| Severity | GammaRegressor | Expected loss per claim event |
| Premium | TweedieRegressor | Pure premium (frequency × severity) |

## Intended Use

- Educational and demonstration purposes only
- Exploration of actuarial GLM modelling with scikit-learn
- Reference implementation for model-serving and explanation patterns in Streamlit
- Portfolio review of ML engineering practices

## Non-Intended Use

- **Not** for production insurance underwriting
- **Not** for binding premium quotations or coverage decisions
- **Not** for regulatory or actuarial submission
- **Not** for processing real policyholder or customer data
- **Not** as a replacement for qualified actuarial analysis

## Training Data

- **Type**: Fully synthetic — no real insurance records were used.
- **Rows**: 4,000 synthetic observations.
- **Features**: 37 (33 numeric, 4 categorical).
- **Segments**: Simulated across cargo, crop, and route-delay product types; three corridor types; three risk bands.

## Data Limitations

- Synthetic data may not capture real-world claim distributions, tail behaviour, or market-specific risk factors.
- Seasonal, macroeconomic, and geopolitical dynamics are not modelled.
- No real claims data was used for training or validation.

## Model Limitations

- Negative Binomial frequency modelling is not implemented; over-dispersion is documented but not corrected.
- Tweedie model calibration bins show moderate under-prediction in the highest risk segment.
- Models are fixed legacy artifacts; they have not been retrained on post-training data.
- Feature distributions of real policies may differ significantly from the synthetic training set.

## Fairness Limitations

- No fairness or disparate impact analysis has been performed across protected characteristics (age, gender, geography as a proxy, etc.).
- The model must not be used in any context where fair treatment of individuals is a legal or ethical requirement without appropriate auditing by qualified professionals.

## Human Review Requirement

All model outputs are advisory. No binding underwriting, pricing, or coverage decision should be made based solely on this model's outputs. Qualified human review by a licensed actuary or underwriter is required for any real-world application.

## Output Interpretation

| Output | Meaning |
|---|---|
| `expected_annual_frequency` | Expected number of claims per year |
| `expected_severity_per_claim` | Expected loss amount per claim event |
| `pure_premium` | Expected annual loss cost |
| `recommended_min_premium` | Pure premium plus expense, profit, and catastrophe loadings |
| `loss_ratio_projection` | `pure_premium / premium_charged` — a measure of pricing adequacy |
| `risk_trend` | `HARDENING_REQUIRED` / `STABLE` / `EXPANSION_OPPORTUNITY` |
| `recommendation` | Directional pricing guidance |

Loss ratio thresholds:
- ≥ 1.0 → `REPRICE_UP`
- ≥ 0.9 → `HARDENING_REQUIRED` / `INCREASE_PREMIUM_OR_RESTRICT_COVERAGE`
- ≤ 0.45 → `EXPANSION_OPPORTUNITY` / `COMPETITIVE_PRICING_OK`
- Otherwise → `STABLE` / `ACCEPTABLE`
