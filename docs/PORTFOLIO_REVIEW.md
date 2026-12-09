# Portfolio reliability review — 9 December 2026

## Changes
- Reject metric windows outside 1–8,760 hours before date arithmetic.
- Bound history queries to 1–100 results; negative limits cannot request an unbounded query.
- Return HTTP 503 from the benchmark endpoint when the trained model is unavailable.
- Add regression coverage for all three cases.

## Validation
`python model/train_baseline.py` followed by `python -m pytest backend/tests -q`:
**51 passed** on Python 3.12. No external model provider or Pinecone credentials were used.

## Portfolio wording
“Built a FastAPI and React research prototype that diagnoses synthetic tabular
model failures using XGBoost, SHAP, integrity checks and distribution drift tests.”

The supplied resume describes log/metric RCA, Isolation Forest, LSTM,
Elasticsearch and FAISS. Those are not the implementation in this repository.
Keep accuracy and causal claims limited to the synthetic evaluation. The API
still needs authentication and deployment request controls for public use.
