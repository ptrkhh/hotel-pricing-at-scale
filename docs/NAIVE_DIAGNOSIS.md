# Naive service diagnosis

## Executive conclusion

The dominant cost is repeated scalar model evaluation. For 250 items, the service evaluates 18
markups per item: 4,500 calls to `scaler.transform` and `predict_proba`. The model arithmetic is
tiny; the repeated Python/sklearn call boundary, per-row scaling, warning generation, and request-
time artifact load are the expensive design choices.

## Source-level findings

The findings below are from the unchanged [`naive_pricing_service.py`](../naive_pricing_service.py).

| Location | Finding | Cost or consequence |
|---|---|---|
| `price`, lines 35–38 | `joblib.load("pricing_model.pkl")` runs inside every request | Repeated disk/artifact deserialization and model setup; the artifact should be loaded once per worker. |
| `price`, lines 53–73 | Nested item/markup loops make one scaler/model call per candidate | `250 × 18 = 4,500` calls for a normal search. |
| `price`, lines 64–65 | A new Python row/list is assembled for every candidate | Repeated object creation and column lookup around a five-feature vector. |
| `price`, line 66 | `scaler.transform` receives a plain list instead of the fitted feature-name structure | sklearn emits a warning for every call. |
| `price`, lines 68–71 | Revenue and selection happen in Python for every item/candidate | More interpreter overhead and no matrix-level reuse. |
| `price`, line 84 | `print` is used as request logging | No structured outcome, latency, or failure signal. |
| module entry point | `app.run(port=5001)` starts Flask's development server | Not a production worker model and not a capacity strategy. |
| request parsing | Direct dictionary access with no validation or limits | Malformed input can become an unhandled error; excessive work is accepted. |
| failure path | A model or serialization failure escapes unhandled | Flask returns an HTML traceback page and nothing counts the failure, so the caller cannot tell "priced" from "broken" and no dashboard shows it. |

## Microbenchmark evidence

The timing script used the same `pricing_model.pkl`, `scaler`, feature order, and grid. It
suppressed only the known sklearn warning so warning emission would not dominate the isolated
timings. Raw output: [`runs/naive_calls.txt`](../runs/naive_calls.txt).

| Operation | Measured |
|---|---:|
| Warm `joblib.load` | 2.061 ms |
| One-row `scaler.transform` + `predict_proba` | 0.247 ms |
| 4,500 one-row calls at that median cost | 1.11 s |
| One batched 72-row model call (4 star groups × 18 markups) | 0.220 ms |
| Model calls per 250-item request | 4,500 |
| sklearn warning lines per 250-item request | 4,500 |

The isolated one-row multiplication is not a prediction of end-to-end HTTP latency; it explains the
shape of the cost. The real original-service run measured 4.60 seconds at p50 and 12.91 seconds at
p99 because it also pays Python loop overhead, warning output, JSON/HTTP work, artifact loads, and
machine scheduling.

## Root cause, stated simply

The naive implementation treats each item and each candidate markup as an independent model
request. That makes work proportional to:

```text
items × candidate_markups × per-call overhead
```

The minimal correction is not a new optimizer. It is to keep the same grid, build one matrix, call
the existing model once, and perform the item-level revenue calculation in NumPy. With four distinct
star groups, the rebuilt path scores 72 rows in one call instead of making 4,500 one-row calls.

## What was considered

Alternatives and why each was rejected are in the design table in
[`README.md`](../README.md#design-considerations). One is worth pulling out here because it is the
diagnosis, not the design: **adding workers does not fix this.** More processes parallelize a bad
unit of work, but they do not remove the 4,500 calls, the warning spam, the repeated artifact load,
or the per-request Python overhead, they buy a constant factor against a cost that grows with
`items x markups`, and pay for it in memory.

## Design decision

The rebuild keeps the artifact, feature order, 18-point grid, and response contract. It changes only
the evaluation shape and adds the minimum trust-boundary validation and failure signalling needed for
a live path. It deliberately does not add a server-side pricing fallback: it 500s and lets the
caller degrade against its own deadline (README, Resilience). That is why the equivalence tests
compare every claim against the untouched naive service running as an in-process oracle, rather than
against a re-implementation of it.
