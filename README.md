# hotel-pricing-at-scale

A serving experiment: take a naive "pick the revenue-maximizing markup" pricing endpoint (250 hotel rooms per search, logistic-regression booking model) and make it survive ~300–500 searches/sec inside a 40 ms p99 budget. Problem statement: [`PROBLEM.md`](PROBLEM.md). Model and data are synthetic.

## Pricing service rebuild

This replaces the intentionally naive hotel-pricing endpoint with a batched implementation that can
sit in a live search path.

**Result:** both production targets are met with margin. 300 req/s sustained and a 500 req/s burst,
250 items per request, land at a **p99 of 9.5-12 ms against the 40 ms budget**, with over 99.5% of
searches priced by the model. The naive service could not price a single request inside that budget
at 1/60th of the target load. Full numbers and their limits: [`RESULTS.md`](docs/RESULTS.md).

## Quick start

Run from the project root; the model artifact is loaded relative to the current directory.

```bash
PRICING_WORKERS=4 PROMETHEUS_MULTIPROC_DIR=/tmp/prom .venv/bin/python serve.py
```

Use `serve.py`, **not** `uvicorn --workers N`, see [the TCP_NODELAY section](#the-40-ms-that-had-nothing-to-do-with-pricing).

```bash
# price a request
curl -s http://127.0.0.1:5001/price \
  -H 'content-type: application/json' \
  -d '{"context":{"device_type":"mobile","user_segment":"returning_user","lead_time_days":5},"items":[{"inventory_id":"INV1","star_rating":4,"base_fare_usd":150}]}'

curl -s http://127.0.0.1:5001/          # health: model hash, feature order, grid points, pid
curl -s http://127.0.0.1:5001/metrics   # prometheus exposition

.venv/bin/python -m pytest test_pricing_service.py -q          # 38 tests
.venv/bin/python benchmark.py --url http://127.0.0.1:5001/price --rate 300 --duration 300
.venv/bin/python optimizer_compare.py                          # grid vs solver comparison
```

### Docker

Build and run the serving image:

```bash
docker build --tag pricing-service:local .
docker run --detach --name pricing-service --publish 5001:5001 pricing-service:local
```

Smoke-test the running container:

```bash
curl -s http://127.0.0.1:5001/
curl -s http://127.0.0.1:5001/metrics
curl -s http://127.0.0.1:5001/price \
  -H 'content-type: application/json' \
  -d '{"context":{"device_type":"mobile","user_segment":"returning_user","lead_time_days":5},"items":[{"inventory_id":"INV1","star_rating":4,"base_fare_usd":150}]}'
```

Stop the local container with `docker stop pricing-service`. The build-time import gate
verifies the model artifact before the image is created. This host produced a `linux/arm64` image;
verify or set the target platform before deploying elsewhere.

## Contract

The request and response shapes remain compatible with `naive_pricing_service.py`:

- The model receives `star_rating`, `lead_time_days`, `is_mobile`, `is_returning`, and
  `markup_shown` in the artifact's stored feature-column order.
- Markup candidates are the 18-point grid from `0.08` through `0.25`.
- Each response is `{"prices": [...]}` with `inventory_id`, `markup`, `price_usd`, and
  `expected_revenue` per item.
- `price_usd` is rounded to two decimals and `expected_revenue` to four decimals.
- `markup` and `price_usd` match the naive service exactly for valid inputs. Batched
  `expected_revenue` is allowed a `1e-4` difference because the model can make tiny
  floating-point reductions differently for a matrix than for one-row calls.

## What changed

`pricing_service.py` loads the scaler and model once at import time, verifies the artifact's
feature names, computes an artifact hash, and warms the model before serving traffic.

For one request, it:

1. Deduplicates items by `star_rating`.
2. Builds one `(distinct_stars * 18, 5)` feature matrix.
3. Calls `transform` and `predict_proba` once.
4. Expands probabilities back to every item, computes revenue, and uses `argmax` per item.

This preserves first-tie behavior, including the all-zero-probability case, without assuming that
every hotel has one of only five star ratings.

The request layer reads and validates the body with Pydantic and rejects more than 2,000 items.
Invalid input returns 422. Request-size and slow-upload limits belong at the ingress layer rather
than in this small service.

### Resilience

**The service has no pricing fallback of its own.** If scoring fails, or produces non-finite
revenue, the request raises and returns HTTP 500 `{"detail": "internal error"}` with
`outcome="error"`. It never invents a markup: a made-up price is indistinguishable from a real one
in the response body, so a silent default would put unpriced inventory in front of customers and
hide the outage from every dashboard that matters. Model-load failure is likewise a startup
failure, not a per-request substitution.

Degradation belongs to the caller, which is the only party that knows its own deadline. The
benchmark client shows the intended shape: one attempt inside a 30 ms budget, validate the body
before trusting it, and on any failure (timeout, 500, untrustworthy body) price locally at its own
default markup. That keeps search available without the pricing service ever asserting a number it
did not compute.

A caller that hits its own deadline and disconnects is counted as `client_disconnect`, not as a
server error, and logged without a stack trace. That distinction was found under overload testing:
counting it as `error` pages the wrong team and amplifies logs exactly when that hurts most.

### Observability

- `GET /`, the responding worker's model SHA-256, the artifact's feature order, grid points and
  PID. A 200 also proves the warm-up prediction passed, since the module asserts it at import and
  cannot serve otherwise. It proves what *that* worker loaded; with
  several workers behind one port it is not a claim about the others.
- `GET /metrics`, `pricing_requests_total{outcome}` (`ok`/`invalid`/`client_disconnect`/
  `error`), `pricing_items_total`,
  `pricing_markup_total{markup}`, and a `pricing_request_seconds` histogram whose buckets place the
  40 ms budget on an exact boundary, so the SLO is a bucket ratio rather than an interpolation.
  With `PROMETHEUS_MULTIPROC_DIR` set, multiprocess mode aggregates all workers; without it a scrape
  would report one arbitrary worker's counters as the whole service.
- One JSON log line per request: request id, status, outcome, item count, distinct stars, duration,
  worker PID. A 500 is logged by the exception handler as one line with the exception type and no
  traceback: Starlette re-raises afterwards, so uvicorn already logs the stack once, and two
  tracebacks per failed request is log amplification exactly when it is least affordable.
- Markup counters are incremented once per distinct markup (`collections.Counter`), not once per
  item, so instrumentation does not become the hot path. The label is formatted `%.4f` so that
  narrowing the grid cannot silently fold two markups onto one label.

**The histogram measures handler time only.** That gap is not academic: during this work the server
histogram read healthy while clients saw 44 ms, and again while they saw 1,000 ms, for two entirely
different reasons. Client-side latency and fallback ratio are the SLO source of truth.

## The 40 ms that had nothing to do with pricing

Moving from 1 worker to 4 made every request *slower* by a flat ~44 ms, at any payload size, on
keep-alive connections only, with the server's own histogram reporting sub-10 ms throughout.
`uvicorn`'s multi-worker path leaves `TCP_NODELAY` unset on accepted sockets, so every response
waits on the peer's delayed ACK. `serve.py` fixes it at socket creation: **44.1 ms → 1.2 ms per
request**, and every multi-worker number depends on it.

Mechanism, measurements, and what failed to catch it:
[`RESULTS.md`](docs/RESULTS.md#the-40-ms-that-had-nothing-to-do-with-pricing).

## Design considerations

| Consideration | Chosen | Considered but not chosen | Reason |
|---|---|---|---|
| Model-call granularity | One batched call per request | 18 calls per item | The naive path makes 4,500 model calls for 250 items; batching removes repeated Python and sklearn overhead. |
| Repeated feature rows | Deduplicate by star rating, then expand revenue per item | Hard-code five star values | Star ratings are validated as finite floats and may contain 250 distinct values. |
| Markup search | Keep the existing 18-point grid | `scipy.optimize.minimize_scalar`, or a closed-form solve of the first-order condition | Measured at 250 distinct stars: scipy scores 22% more model rows than the grid and costs 3,000x, because its scalar signature has no batched entry point. The closed form is faster but hard-codes "the model is a logistic regression". See [`RESULTS.md`](docs/RESULTS.md#stretch-goal-is-grid-search-worth-replacing). |
| Model lifetime | Load once during worker startup | Load the pickle on every request | Loading per request is avoidable latency and turns artifact problems into request failures. |
| Parallelism | Separate worker processes via `serve.py` | `uvicorn --workers N`; threads or a request thread pool | The scoring path is CPU-bound, so processes; and the uvicorn CLI's multi-worker path costs 40 ms per request. |
| HTTP framework | FastAPI with uvicorn | Keep the Flask development server; add Ray Serve | FastAPI supplies raw-body handling and validation with little code. Ray Serve adds serving machinery not justified by this single artifact. |
| Input policy | Strict finite numeric fields, positive bounded fares, item cap | Preserve every permissive behavior of the naive endpoint | Trust-boundary validation prevents booleans, numeric strings, overflow, and unbounded model work from reaching the service. |
| Pricing failure | Return 500 and let the caller degrade | Serve a default-markup response; retry inside the pricing request | A fabricated price is unlabelled in the response body and hides the outage; the caller already has a deadline and a local fallback, and a retry spends the budget it is meant to protect. |
| Client disconnect | Its own outcome, no stack trace | Let it fall into the catch-all as `error` | Found under overload: it is the caller's deadline policy working, and alerting on it pages the wrong team. |
| Rounding | Use `np.round` on NumPy values | Python's `round()` on converted floats | The naive service rounds NumPy scalars; changing algorithms changes real prices at half-cent boundaries. |
| Metrics under multiple workers | `prometheus_client` multiprocess mode | One registry per worker behind one port | A scrape otherwise reports an arbitrary worker's counters as the whole service. |
| Load generation | Open-loop, arrivals on an absolute schedule, lag reported separately | Closed loop only | A closed loop cannot show queue growth, and without a separate lag number client saturation reads as server latency. |

## Next steps

1. Report the `TCP_NODELAY` bug upstream to uvicorn, and add a keep-alive latency smoke test so this
   class of transport regression cannot pass CI again.
2. Define the ingress limits (max body size, body-read timeout, connection and rate limits).
3. Before production: shadow traffic against the naive oracle, canary at 1/10/50/100% with gates on
   client p99 and fallback ratio, and keep a kill switch for client-side local pricing.

## AI assistant usage

A combination of Claude Code (Opus 5) and Codex (GPT-5.6 Luna) were used in this project.
