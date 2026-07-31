# Legacy Study 2 results — provenance only

The original result file is deliberately preserved:

- Path: `data/real_model_results/model_results.json`
- SHA-256: `50ed7b43beb7725fbed0eb954e50ea40f2b2aab218d004e61efa30fc20346d58`
- Historical headline: LightGBM 98.4% test balanced accuracy
- Status: superseded; do not use for current scientific claims
- Reason: global gene/probe feature selection and test-influenced historical workflow

Current result file:

- Path: `data/real_model_results_leakage_free/model_results.json`
- SHA-256: `2224b48cfb99483e081655178ce2fd5b24c9112a6e83b52f2b647a38000dc230`
- Protocol: train-only top-2000 gene/probe selection, train-only scaling,
  champion selected by training cross-validation
- CV champion: XGBoost, 98.0% held-out balanced accuracy

The legacy file must not be overwritten. Keeping distinct paths preserves the
audit trail and prevents historical scripts from silently consuming changed
results.
