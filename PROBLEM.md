# Problem: Serving Real-Time Price Optimization at Scale

**Timebox:** ~4–5 hours. A cap, not a target.

**Scope note:** This experiment is about **serving** a pricing decision reliably at production traffic and volume — not about model quality. Model accuracy is out of scope; no retraining.

---

## Background

Imagine a travel platform that sells hotel room inventory. Each unit of inventory has a **base fare** (owed to the supplier) and is sold at a **markup**:

```
sell_price = base_fare × (1 + markup)
revenue    = base_fare × markup      (per booking)
```

A data scientist trained a model predicting booking probability as a function of markup and customer context (device, lead time, user segment, star rating). The idea: for every inventory shown to a user, search across the allowed markup range (8%–25%) and pick whichever markup maximizes **expected revenue** (`P(book) × base_fare × markup`).

This needs to happen **live**, per search, for every inventory a user could see:

- A search returns **25 hotels**.
- Each hotel has **10 inventories** (room types).
- That's **250 inventories to price, per search, in real time.**

Start from the trained model and a first-pass pricing service that proves the approach works. It's functionally correct — but it was written to validate the idea, not to survive production traffic or this item volume. The goal: take it from "works on my laptop" to "ready to sit in the live search path."

**All data/models here are synthetic and built for this experiment only.**

---

## Starting Point

- **`pricing_model.pkl`** — the trained model artifact (scikit-learn logistic regression + scaler + feature column order, saved with `joblib`). Predicts `P(booked)` given `[star_rating, lead_time_days, is_mobile, is_returning, markup_shown]`.
- **`naive_pricing_service.py`** — a working reference implementation. Read it carefully; it has more than one issue, and they compound.
- **`benchmark.py`** — a load-testing script you can point at any running pricing endpoint. Modify it or write a new one as needed.
- **`requirements.txt`** — what's needed to run the naive service and benchmark script as-is.

### Request/response contract
Request:
```json
{
  "context": {"device_type": "mobile", "user_segment": "returning_user", "lead_time_days": 5},
  "items": [
    {"inventory_id": "INV00001", "star_rating": 4, "base_fare_usd": 150.0},
    ...
  ]
}
```
Response: a markup, price, and expected revenue for each `inventory_id`. See the naive service for the exact shape — preserve it; don't change what the model receives or what the response contains, only how efficiently you compute it.

---

## Production Requirements

This service sits in the **critical path** of live search requests.

- **Traffic:** sustained ~300 searches/sec at peak, bursting to ~500/sec. Each search request prices up to 250 items.
- **Latency budget:** the pricing step must add no more than **40ms at p99** to the overall search response.
- **Availability:** if pricing is slow or unavailable, search must not break. Some fallback/degradation behavior is expected (e.g., a safe default markup).
- **Operability:** basic observability matters — this needs to be debuggable at 2am, not just fast.

---

## Plan

### 1. Establish a baseline
Run `benchmark.py` against the naive service with a realistic payload (250 items). Record what you find.

### 2. Diagnose
Look at `naive_pricing_service.py` and identify what's actually costing time. There is more than one issue here, and they multiply against each other — think about what happens as item count *and* the number of candidate markups both grow.

### 3. Rebuild it
Refactor or rewrite the service to meet the production requirements. Any framework/tooling is fine — there's no required tech stack.

Beyond the obvious performance fixes, consider: does every candidate markup actually need to be evaluated with a full model call, or is there a smarter way to search for the revenue-maximizing point? This is optional, but worth at least reasoning about in your design doc even if you don't implement it.

### 4. Add resilience and observability
- Handle malformed input gracefully.
- Add fallback behavior for when pricing is too slow or fails.
- Add basic logging/metrics — tell us what you'd track, and show at least a minimal version.

### 5. Re-benchmark
Run the same benchmark against your rebuilt version. Report before/after numbers.

### 6. Write a short design doc (README is fine)
Cover:
- What you changed and why.
- Whether/how your solution meets the latency and throughput targets — and if it doesn't fully get there, what would close the gap.
- Your fallback/degradation strategy.
- Your monitoring/alerting plan.
- How you'd load-test and roll this out safely in production before trusting it with 100% of live traffic.

---

## Optional Stretch Goals
*(Only if time allows.)*

- Containerize your service (a `Dockerfile` is enough).
- Simulate horizontal scaling locally and show the aggregate throughput improvement.
- Implement a smarter-than-grid-search optimization over the markup range (e.g., something from `scipy.optimize`) and compare its accuracy/speed tradeoff against the full grid search.

---

## Deliverables

- Your rebuilt pricing service code.
- The benchmark script and your before/after results.
- The design doc.

## A Few Notes

- AI coding assistants are fair game.
- The point isn't a perfect, fully productionized system in 4–5 hours — it's reasoning about the gap between "works" and "works at this scale," and prioritizing under a time constraint.
- If time runs out, document what would come next.
- Worth thinking through "what if" variations (e.g., "what if a search returned 100 hotels instead of 25," or "what if the markup range needed to be tested at finer granularity").
