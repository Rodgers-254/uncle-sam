# Public Release Notes

## Uncle Sam — Initial Public Release

This repository was prepared as a clean, public-safe insurance ML demo. The following items were intentionally excluded or sanitized.

---

## Intentionally Excluded

### Company and Platform Branding
- All internal company and product names have been removed or genericized.
- No employer, client, or internal project names appear in source code, documentation, or metadata.

### Internal Platform References
- No references to internal AI platform infrastructure, services, or APIs.
- No internal database table names, schema references, or ORM models.
- No internal Redis key namespaces or cache configuration.
- No internal MLflow experiment IDs, run paths, or artifact URIs.
- No references to internal microservices, API endpoints, or service mesh configuration.

### Private Configuration
- No `.env` files, API keys, service tokens, or private credentials.
- No database connection strings, host names, usernames, or passwords.
- No internal rate-limit constants, tenant IDs, or organization-specific configuration.

### Logs
- `insurance_run.log` excluded. No production or development log files are committed.

### Private and Raw Datasets
- `insurance_dataset_snapshot.parquet` excluded. No dataset snapshots, raw data files, or training data are committed. The model was trained on synthetic data; only the trained artifact binaries are included.

### Internal Source Code
- Internal dependency modules (database connectors, cache clients, market intelligence connectors, ML traceability helpers) are not included. The public package re-implements only the logic necessary to serve predictions from the artifacts.
- Internal decentralized identity references (DIDs, tenant scoping, actor/subject tracking) have been removed.
- Redis caching has been removed; the public version is stateless.
- Database logging (`log_decision_to_db`) has been removed.
- External weather/climate API enrichment has been removed; the public version accepts weather values directly from the user or uses safe defaults.

### Production Integrations
- No CI/CD pipeline secrets or deployment configuration.
- No cloud provider credentials or infrastructure references.
- No internal monitoring, alerting, or observability integrations.

---

## What Was Sanitized (Not Excluded)

| File | Sanitization |
|---|---|
| `models/insurance_training_manifest.json` | Removed internal model name, git commit hash, and internal artifact URI. Retained: model version, training timestamp, artifact file list, and synthetic data declaration. |
| `models/insurance_model_card.md` | Removed internal branding from title and rewritten as a public-facing model card. |

---

## Public Safety Verification

Before the initial commit, the following checks were run:

- `python -m compileall .` — all Python files compile cleanly
- `python scripts/sanitize_scan.py` — no blocked terms, secrets, or private paths detected
- `python -m pytest -q` — all tests pass
