# Load test results

Raw output: [`runs/load_tests.txt`](../runs/load_tests.txt),
[`runs/load_tests_overload.txt`](../runs/load_tests_overload.txt),
[`runs/optimizer_compare.txt`](../runs/optimizer_compare.txt).

## How to read these numbers

Every run below put the load generator on the **same six CPUs as the server**. That is a real
limitation, not a footnote: above roughly 500 req/s the generator is the binding constraint, and
two identical runs of the same over-target config disagreed by a factor of three. Numbers at and
below 500 req/s reproduced across repeats; numbers above it did not, and are reported as
unmeasurable rather than as a capacity claim.

The client measures latency **from the scheduled arrival**, not from send time, and reports its own
scheduling lag separately. When that lag is large, the run is measuring the harness. All runs use
250 items per request, a 30 ms caller deadline, one attempt and no retry.

Environment: aarch64 WSL2, 6 CPUs, Python 3.13.11, plain uvicorn (no uvloop/httptools).

## Before and after

The "before" is the unmodified `naive_pricing_service.py` under the same open-loop client, at a
rate 60x below the production target.

| | naive, 5 req/s | rebuilt, 300 req/s | rebuilt, 500 req/s |
|---|---:|---:|---:|
| Workers | 1 | 4 | 4 |
| Priced by the model within the caller's 30 ms budget | **0%** | **99.84%** | **99.59%** |
| Local fallback | 100% | 0.16% | 0.41% |
| E2E p50 | 35.5 ms | 4.6 ms | 4.7 ms |
| E2E p95 | 208.0 ms | 6.3 ms | 6.5 ms |
| **E2E p99** | **625.0 ms** | **9.5 ms** | **12.0 ms** |
| Server CPU | 0.95 cores | 0.42 cores | 0.59 cores |

The naive service could not price a single request inside the 30 ms budget at 1/60th of target
load, while saturating a core.

### The required closed-loop baseline

Taken first, against the unmodified `benchmark.py`, `naive_pricing_service.py` and
`pricing_model.pkl`, with `benchmark.build_payload(250)`. Raw output:
[`runs/naive_c1.txt`](../runs/naive_c1.txt).

```bash
.venv/bin/python -c 'from naive_pricing_service import app; app.run(port=5001)'
.venv/bin/python benchmark.py --url http://127.0.0.1:5001/price \
  --concurrency 1 --requests 20 --items 250 --timeout 120
```

| Requests | Concurrency | Items/req | Errors | p50 | p95 | p99 | Throughput |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1 | 250 | 0 | 4,597.9 ms | 12,907.7 ms | 12,907.7 ms | 0.20 req/s |

Wall time 101.79 s. Single-stream, so it measures per-request cost rather than queueing, enough to
rule the naive path out of a 40 ms budget, not enough for a target-load claim, which is why the
open-loop runs above exist. The run also emitted 90,000 sklearn feature-name warnings
(20 × 250 × 18) into a ~19 MB log: synchronous work, and a log stream nobody can read at 2am.

**Both production targets are met with margin.** 300 req/s sustained and a 500 req/s burst both
land at a p99 of roughly 10-12 ms against a 40 ms budget, with over 99.5% of searches priced by the
model.

## Worker scaling

| Workers | Rate | Priced by model | E2E p99 | Server CPU | Client lag p50 |
|---:|---:|---:|---:|---:|---:|
| 1 | 300 | 99.66% | 13.7 ms | 0.33 cores | 0.7 ms |
| 4 | 300 | 99.84% | 9.5 ms | 0.42 cores | 0.7 ms |
| 4 | 500 | 99.59% | 12.0 ms | 0.59 cores | 0.7 ms |
| 1 | 650 | 28.96% | 882.6 ms | 0.57 cores | **22.8 ms** |
| 2 | 650 | 40.45% | 761.1 ms | 0.74 cores | **20.0 ms** |
| 4 | 650 | 36.07% | 769.2 ms | 0.79 cores | **20.9 ms** |

**Horizontal scaling could not be demonstrated as a throughput improvement, because there is no
throughput deficit to improve.** A single worker already serves the 500 req/s burst target using
0.33 cores. Adding workers moves p99 from 13.7 ms to 9.5 ms at 300 req/s and nothing more.

At 650 req/s every worker count collapses together, and the reason is in the last column: client
scheduling lag jumps from 0.7 ms to over 20 ms while the server is still under 0.8 of 6 cores. That
is the generator failing, not the service. Sampling response validation (1 in 25) did not move it
either, 38.2% vs 36.1% served, which locates the client's cost on the request side rather than in
response parsing.

What the CPU column does support is an extrapolation: the service spends about **1.4 ms of CPU per
250-item request**, so one core is worth roughly 700 req/s and workers should scale close to
linearly until the JSON/socket layer binds. That is an inference from measured CPU, not a measured
throughput ceiling, and I would not present it as one.

## Above 500 req/s: not measurable here

Two runs of the identical 1-worker, 800 req/s config:

| Run | Priced by model | E2E p99 | Server CPU |
|---|---:|---:|---:|
| First | 74.84% | 855.9 ms | 0.71 cores |
| Repeat | 23.18% | 926.2 ms | 0.54 cores |

A 3x spread on the same configuration means the box, not the service, decides the result. Eight
processes (4 workers + 4 client shards) on six CPUs is oversubscribed, and the server never exceeded
0.92 cores in any run at any rate. I am reporting this rather than quoting the flattering run.

Closing that gap needs the load generator on separate hosts, ideally a native one (wrk/k6) rather
than Python, given that the client here costs more CPU per request than the server does.

## Degradation under overload

Overload behaviour is the part these runs *do* establish, because it does not depend on precise
throughput. At 800 and 1,100 req/s the service degrades the way it was designed to:

- It never returned a 5xx from the pricing path. In the final-code re-runs `outcome="error"` is
  zero; in the first pass the only non-zero `error` counts (1, 3, 9) were the misclassified client
  disconnects described below.
- Latency for served requests stayed bounded. At 1,100 req/s the server histogram shows **99.4% of
  the requests it actually handled completing within the 40 ms budget** (53,529 of 53,840), and
  74.3% within 20 ms. The service does not get slower per request under overload; it just receives
  fewer requests, because callers give up first.
- Excess load became **client-side local fallback**, which is the intended behaviour: the caller's
  30 ms deadline expires, it prices locally at the default markup, and search still renders.

One real defect surfaced here. Under overload, callers hit their deadline and disconnect, which
raises `ClientDisconnect` from `await request.body()`. That was landing in the catch-all handler as
`outcome="error"` with a full stack trace per occurrence, an alert on the wrong team plus log
amplification at exactly the wrong moment. It is now a distinct `client_disconnect` outcome with no
traceback, and the overload re-runs confirm it: `error` is gone, `client_disconnect` reports 8, 2
and 12.

## Where the time actually goes

Scoring cost as a function of distinct star ratings, which sets the model matrix height. 250 items
per call, median of 300 calls, `price_items` only — no HTTP, parsing or serialisation. Raw output:
[`runs/handler_cost_by_stars.txt`](../runs/handler_cost_by_stars.txt), reproduced with:

```bash
.venv/bin/python -c "
import statistics, time, pricing_service as ps
ctx = ps.Context(device_type='mobile', user_segment='returning_user', lead_time_days=5)
for k in (4, 25, 100, 250):
    items = [ps.Item(inventory_id=f'I{i}', star_rating=1 + 4 * (i % k) / (k - 1), base_fare_usd=150.0)
             for i in range(250)]
    t = [(lambda s=time.perf_counter(): (ps.price_items(ctx, items), (time.perf_counter() - s) * 1000)[1])()
         for _ in range(300)]
    print(f'{k:3d} distinct stars  {k * 18:5d} model rows  median {statistics.median(t):.3f} ms')
"
```

| Distinct stars | Model matrix | `price_items` |
|---:|---:|---:|
| 4 | 72 rows | 0.342 ms |
| 25 | 450 rows | 0.370 ms |
| 100 | 1,800 rows | 0.474 ms |
| 250 | 4,500 rows | 0.523 ms |

**A 62x larger model matrix costs 53% more scoring time.** And scoring is itself the minority of the
handler: at 4 distinct stars it is 0.342 ms inside a handler that the 300 req/s histogram puts under
1 ms for 90.2% of requests (80,966 of 89,724). After batching, the model call is no longer the
dominant per-request cost — validating and serialising 250 items is. This also answers the "what if
every item has a different star rating" case directly: it is a 53% increase in the *scoring* term,
which is a few tenths of a millisecond against a 40 ms budget, not a 62x one.

## The 40 ms that had nothing to do with pricing

Worth stating separately because it nearly shipped. Moving from 1 worker to 4 made every request
*slower* by a flat ~44 ms, at any payload size, on keep-alive connections only:

| Config | Per-request cost, keep-alive |
|---|---:|
| 1 worker | 1.3 ms |
| 4 workers, `uvicorn --workers 4` | 44.1 ms |
| 4 workers, via `serve.py` | 1.2 ms |

`uvicorn`'s multi-worker path builds its listening socket as `socket.socket(family=AF_INET)`, which
leaves `proto = 0`. Accepted sockets inherit it, and asyncio's `_set_nodelay` is guarded by
`sock.proto == IPPROTO_TCP`, so `TCP_NODELAY` is silently skipped and Nagle stays on. Responses then
wait on the peer's ~40 ms delayed ACK. The single-worker path resolves through `getaddrinfo`, gets
`proto = 6`, and is unaffected, which is why one worker looked fine.

`serve.py` creates the socket with `IPPROTO_TCP` explicitly. Every multi-worker number above depends
on it; `uvicorn --workers N` would blow the entire 40 ms budget on its own.

Note what did *not* catch this: the unit suite passed throughout, the server's own latency histogram
read healthy the whole time because the stall happens after the handler returns, and the original
closed-loop benchmark opened a fresh connection per request, so it never held a keep-alive
connection open. (The closed-loop mode now shares one client, which would expose it.)

## Stretch goal: is grid search worth replacing?

Full output in [`runs/optimizer_compare.txt`](../runs/optimizer_compare.txt).

All three measured in one process so the timings are mutually comparable:

| Strategy | Model rows | Model calls | ms/req (k=250) | Agrees with grid |
|---|---:|---:|---:|---:|
| `grid18` (shipped) | 4,500 | 1 | 0.505 | — |
| `scipy` (`minimize_scalar`, bounded Brent) | 5,500 | 5,500 | 1,534.953 | 100% |
| `newton` (closed-form first-order condition) | 0 | 0 | 0.162 | 100% |

Three things worth saying out loud:

**With this artifact, 5,000 of 5,000 optima land on the 0.25 cap.** Expected revenue is still rising
at the top of the allowed range, so the grid evaluates 18 points to return the boundary every time.
Nothing in the service assumes that, and the suite pins interior optima by retraining the
coefficient, but it means the shipped model has no interior optimum to find.

**`scipy` costs 3,000x, and the cost is the call boundary, not the arithmetic.**
`scipy.optimize.minimize_scalar` takes a scalar objective, so there is no batched entry point to
hand it: 250 distinct star ratings become 250 independent solves of ~22 sequential single-row
`predict_proba` calls. It scores **5,500 model rows to the grid's 4,500** — 22% more arithmetic —
and takes **3,000x longer**, because it spends 5,500 call boundaries doing it instead of 1. That is
the naive service's bug in a different costume, and it is the whole thesis of this rebuild.

Note what this row does *not* separate: `scipy` is both sequential in markup and scalar in star
group, so its gap bundles the cost of not knowing the candidates up front with the cost of its API
shape. Separating them needs a batched-but-sequential control (golden-section vectorised across
star groups). I measured one during this work — it landed around 19x the grid, putting most of the
remaining gap on the API rather than on sequencing — but it is a bespoke optimizer whose only job
was to produce that number, so it is not in the shipped comparison.

So the answer to the problem statement's "is there a smarter way" is: reaching for the library the problem statement names
costs 3,000x, because its shape does not fit the problem, and nothing here beats one batched call.

`newton` is the version that does. It exploits the fact that a logistic regression's logit is affine
in markup, solves `1 + B·m·(1-σ(A+Bm)) = 0` directly, and touches the model not at all. I still would
not ship it. It buys ~0.34 ms on a request that costs ~1.4 ms of CPU dominated by parsing and
serialisation, so it is not the bottleneck; and it hard-codes "the model is a logistic regression",
which stops being true the first time the data scientist ships gradient boosting. On a forced
interior optimum the continuous solution earns **+0.0342%** expected revenue over the grid, real,
but a product decision about changing customer-visible prices, not a performance argument.

The grid stays.
